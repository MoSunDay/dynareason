"""Batched Frozen-KB-Randomization 10v10 Self-Play Rollout & H2H Evaluator (TODO #16).

Pure functional module (zero classes; strictly <= 400 lines).
Runs B parallel 10v10 environments where every episode samples a brand-new unseen
procedural ruleset KB_i on reset(), executes batched 10-unit autoregressive
coordinated decoding with live Tier-2 Delta-Rule fast weights, computes CTDE
potential-based + terminal win/loss GAE advantages, and evaluates side-swapped
mirrored head-to-head matches (candidate vs v1-Meta) with zero first-mover bias.
"""

import math
import random

import torch
import torch.nn.functional as F

from dynareason.compiler.episode_fast_weights import (
    new_episode_fast_weights, update_episode_fast_weights,
)
from dynareason.core.decision_heads import (
    init_coordination_context, update_coordination_context,
)
from dynareason.meta_combat.combat_featurizer import (
    collate_combat_batch, featurize_combat_instance,
)
from dynareason.meta_combat.combat_model import forward_combat_reasoner
from dynareason.meta_combat.ruleset_gen import generate_procedural_ruleset
from dynareason.meta_combat.sim_engine import (
    estimate_action_mechanics, init_battle_state, legal_actions_for_unit, resolve_turn,
)


def _sub(params, prefix):
    n = len(prefix)
    return {k[n:]: v for k, v in params.items() if k.startswith(prefix)}


def _shell_oracle(uid, leg):
    n = len(leg)
    return {
        "actor_uid": uid, "legal_actions": leg,
        "pi_oracle": [1.0 / n] * n, "v_oracle": 0.0,
        "best_idx": 0, "tactic_family": "lethal_burst",
        "dynamics_gt": [{"damage": 0.0, "lethal": False, "counter_triggered": False, "shield_broken": False}] * n,
    }


def _state_potential(state, side):
    """Potential function Phi(s, side) in [-1, 1] for low-variance telescoping shaping."""
    al_a = al_e = 0
    hp_a = mhp_a = hp_e = mhp_e = 0.0
    for u in state["units"]:
        if u["side"] == side:
            mhp_a += u["max_hp"]
            if u["alive"]:
                al_a += 1
                hp_a += u["hp"]
        else:
            mhp_e += u["max_hp"]
            if u["alive"]:
                al_e += 1
                hp_e += u["hp"]
    side_u = max(int(state["side_units"]), 1)
    unit_diff = (al_a - al_e) / float(side_u)
    hp_diff = (hp_a / max(mhp_a, 1.0)) - (hp_e / max(mhp_e, 1.0))
    return 0.55 * unit_diff + 0.45 * hp_diff


def _terminal_outcome(state, side):
    """Return winner id (0, 1, or -1 draw) and scalar terminal return for `side`."""
    w = state["winner"]
    if w is not None:
        return int(w), (1.0 if int(w) == side else -1.0)
    hp0 = sum(u["hp"] for u in state["units"] if u["side"] == 0 and u["alive"])
    hp1 = sum(u["hp"] for u in state["units"] if u["side"] == 1 and u["alive"])
    m0 = sum(u["max_hp"] for u in state["units"] if u["side"] == 0)
    m1 = sum(u["max_hp"] for u in state["units"] if u["side"] == 1)
    r0 = hp0 / max(m0, 1.0)
    r1 = hp1 / max(m1, 1.0)
    if abs(r0 - r1) < 1e-6:
        return -1, 0.0
    w_res = 0 if r0 > r1 else 1
    diff = (r0 - r1) if side == 0 else (r1 - r0)
    return w_res, max(-0.85, min(0.85, 0.35 * (1.0 if w_res == side else -1.0) + 1.2 * diff))


def _update_tier2_from_enemy(ep, enemy_acts, state, cfg, device):
    if not enemy_acts:
        return ep
    fw_h, fw_dk, fw_dv = cfg["bb"]["fw_heads"], cfg["bb"]["fw_dk"], cfg["bb"]["fw_dv"]
    e_uid, e_ci, _ = enemy_acts[0]
    e_u = state["units"][e_uid]
    k_vec = torch.zeros((fw_h, fw_dk), dtype=torch.float32, device=device)
    v_vec = torch.zeros((fw_h, fw_dv), dtype=torch.float32, device=device)
    k_vec[:, e_uid % fw_dk] = 1.0
    v_vec[:, 0] = e_u["hp"] / max(e_u["max_hp"], 1.0)
    v_vec[:, 1] = e_u["spd"] / 400.0
    v_vec[:, 2] = float(e_ci % 10) / 10.0
    return update_episode_fast_weights(ep, k_vec, v_vec)


def _decode_team_batched(envs, side_list, params, cfg, num_steps, device,
                         greedy=True, temp=1.0, ref_params=None, record=False):
    """Decode coordinated 10-unit actions across B parallel 10v10 envs in 10 GPU calls."""
    n_e = len(envs)
    hd_p = _sub(params, "hd.")
    max_slots = max(int(e["state"]["side_units"]) for e in envs)
    coord_ctxs = [init_coordination_context(1, hd_p) for _ in range(n_e)]
    team_acts = [[] for _ in range(n_e)]
    slot_hist = [[] for _ in range(n_e)]  # list of (a_h_cpu, c_h_cpu, t_h_cpu) for differentiable replay
    records = [[] for _ in range(n_e)]

    for slot in range(max_slots):
        active_idx = []
        feats = []
        legs = []
        cc_list = []
        s_list = []
        for ei, env in enumerate(envs):
            if env["done"]:
                continue
            side = side_list[ei]
            uid = side * int(env["state"]["side_units"]) + slot
            if uid >= len(env["state"]["units"]):
                continue
            u = env["state"]["units"][uid]
            if not u["alive"]:
                continue
            leg = legal_actions_for_unit(env["state"], env["rs"], uid)
            if not leg:
                continue
            if len(leg) == 1 and not record:
                team_acts[ei].append(leg[0])
                continue
            feat = featurize_combat_instance(env["state"], env["rs"], _shell_oracle(uid, leg), env["sym_cache"])
            active_idx.append(ei)
            feats.append(feat)
            legs.append(leg)
            cc_list.append(coord_ctxs[ei])
            s_list.append(env["ep"][side]["S"])

        if not active_idx:
            continue

        batch = collate_combat_batch(feats, device=device)
        cc_t = torch.cat(cc_list, dim=0)
        t2_t = torch.stack(s_list, dim=0)
        with torch.no_grad():
            out = forward_combat_reasoner(
                batch, params, cfg, num_steps=num_steps,
                coord_ctx=cc_t, tier2_fast_weights=t2_t,
            )
            ref_logits = None
            if record and ref_params is not None:
                ref_out = forward_combat_reasoner(
                    batch, ref_params, cfg, num_steps=num_steps,
                    coord_ctx=cc_t, tier2_fast_weights=t2_t,
                )
                ref_logits = ref_out["logits"]

            logits = out["logits"]
            mask_b = batch["cand_mask"].to(torch.bool)
            scaled = (logits / max(float(temp), 1e-4)).masked_fill(~mask_b, -1e9)
            log_p = F.log_softmax(scaled, dim=-1)
            probs = log_p.exp() * mask_b.to(logits.dtype)
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            if greedy:
                picks = logits.argmax(dim=-1)
            else:
                picks = torch.multinomial(probs.clamp_min(1e-8), 1).squeeze(-1)

            for bi, ei in enumerate(active_idx):
                pk = int(picks[bi].item())
                leg = legs[bi]
                chosen = leg[pk]
                team_acts[ei].append(chosen)
                a_h = out["ent_h"][bi, chosen[0]].unsqueeze(0)
                c_h = out["card_h"][bi, chosen[1]].unsqueeze(0)
                t_h = out["ent_h"][bi, chosen[2]].unsqueeze(0)
                if record and len(leg) > 1:
                    nk = len(leg)
                    records[ei].append({
                        "feat": feats[bi],
                        "action_idx": pk, "chosen_act": chosen,
                        "old_logp": float(log_p[bi, pk].item()),
                        "old_val": float(out["value"][bi].item()),
                        "ref_logits": ref_logits[bi, :nk].detach().cpu() if ref_logits is not None else None,
                        "t2_s": s_list[bi].detach().cpu(),
                        "coord_hist": list(slot_hist[ei]),
                    })
                slot_hist[ei].append((a_h.detach().cpu(), c_h.detach().cpu(), t_h.detach().cpu()))
                coord_ctxs[ei] = update_coordination_context(coord_ctxs[ei], a_h, c_h, t_h, hd_p)

    return team_acts, records


def collect_selfplay_rollouts(learner_params, opp_params, ref_params, cfg,
                              world_seeds, num_steps=8, device="cuda:1",
                              max_turns=16, temp=1.0, gamma=0.96, gae_lam=0.95):
    """Collect B parallel randomized-KB 10v10 self-play episodes with CTDE GAE."""
    fw_h, fw_dk, fw_dv = cfg["bb"]["fw_heads"], cfg["bb"]["fw_dk"], cfg["bb"]["fw_dv"]
    envs = []
    learner_sides = []
    opp_sides = []
    for i, ws in enumerate(world_seeds):
        rs = generate_procedural_ruleset(int(ws), scale="10v10")
        st = init_battle_state(rs, state_seed=int(ws) * 17 + 5, randomize_midgame=False, mirrored=True)
        ls = i % 2  # alternate Side 0 / Side 1 symmetrically
        learner_sides.append(ls)
        opp_sides.append(1 - ls)
        envs.append({
            "rs": rs, "state": st, "done": False, "sym_cache": {},
            "ep": [
                new_episode_fast_weights(fw_h, fw_dk, fw_dv, device=device, episode_id="e%d-0" % ws),
                new_episode_fast_weights(fw_h, fw_dk, fw_dv, device=device, episode_id="e%d-1" % ws),
            ],
            "turn_recs": [], "turn_rewards": [], "turn_vals": [],
        })

    for _ in range(int(max_turns)):
        if all(e["done"] for e in envs):
            break
        pots_before = [_state_potential(e["state"], learner_sides[i]) for i, e in enumerate(envs)]
        l_acts, l_recs = _decode_team_batched(
            envs, learner_sides, learner_params, cfg, num_steps=num_steps,
            device=device, greedy=False, temp=temp, ref_params=ref_params, record=True,
        )
        o_acts, _ = _decode_team_batched(
            envs, opp_sides, opp_params, cfg, num_steps=num_steps,
            device=device, greedy=False, temp=0.45, ref_params=None, record=False,
        )
        for i, env in enumerate(envs):
            if env["done"]:
                continue
            ls = learner_sides[i]
            prev_st = env["state"]
            nxt = resolve_turn(prev_st, env["rs"], l_acts[i] + o_acts[i])
            env["state"] = nxt
            env["ep"][ls] = _update_tier2_from_enemy(env["ep"][ls], o_acts[i], nxt, cfg, device)
            env["ep"][1 - ls] = _update_tier2_from_enemy(env["ep"][1 - ls], l_acts[i], nxt, cfg, device)

            pot_after = _state_potential(nxt, ls)
            r_t = 0.65 * (pot_after - pots_before[i])
            if nxt["winner"] is not None:
                env["done"] = True
                _, term_r = _terminal_outcome(nxt, ls)
                r_t += term_r
            if l_recs[i]:
                # Per-unit MARL marginal credit: penalize overkill on already-doomed targets,
                # reward real multi-target AoE & live-enemy effective damage / kills!
                rem_eff = {u["uid"]: u["hp"] + u["shield"] for u in prev_st["units"] if u["alive"]}
                al_en = [u for u in prev_st["units"] if u["side"] != ls and u["alive"]]
                for rec_u in l_recs[i]:
                    act_u = rec_u["chosen_act"]
                    uid_u, ci_u, tid_u = act_u
                    c_u = env["rs"]["cards"][ci_u]
                    m_u = estimate_action_mechanics(prev_st, env["rs"], act_u)
                    credit = 0.0
                    if c_u["power_pct"] > 0.0 and c_u["target_side"] == "enemy":
                        if rem_eff.get(tid_u, 0.0) <= 1e-6:
                            credit -= 0.22  # pure overkill waste onto already-doomed target!
                        else:
                            t_mhp = max(prev_st["units"][tid_u]["max_hp"], 1.0)
                            eff_d = min(rem_eff[tid_u], m_u["damage"])
                            rem_eff[tid_u] = max(0.0, rem_eff[tid_u] - eff_d)
                            credit += 0.16 * min(1.5, eff_d / t_mhp)
                            if rem_eff[tid_u] <= 1e-6:
                                credit += 0.14  # confirmed real kill
                            if c_u["target_count"] > 1:
                                extra = min(int(c_u["target_count"]) - 1, max(len(al_en) - 1, 0))
                                credit += 0.09 * extra * min(1.2, m_u["damage"] / t_mhp)
                    elif c_u["archetype"] == "revive_ally" and m_u["heal"] > 0.0:
                        credit += 0.16
                    elif c_u["archetype"] == "cleanse_unseal" and prev_st["units"][tid_u]["sealed"] > 0:
                        credit += 0.14
                    rec_u["unit_credit"] = credit
                v_mean = sum(x["old_val"] for x in l_recs[i]) / float(len(l_recs[i]))
                env["turn_recs"].append(l_recs[i])
                env["turn_rewards"].append(r_t)
                env["turn_vals"].append(v_mean)

    # Terminal reward for battles reaching max_turns + compute turn-level GAE
    transitions = []
    wins = draws = 0
    for i, env in enumerate(envs):
        ls = learner_sides[i]
        w_id, term_r = _terminal_outcome(env["state"], ls)
        if not env["done"] and env["turn_rewards"]:
            env["turn_rewards"][-1] += term_r
        if w_id == ls:
            wins += 1
        elif w_id == -1:
            draws += 1

        rews = env["turn_rewards"]
        vals = env["turn_vals"]
        n_t = len(rews)
        if n_t == 0:
            continue
        advs = [0.0] * n_t
        gae = 0.0
        for t in range(n_t - 1, -1, -1):
            v_next = 0.0 if (t == n_t - 1) else vals[t + 1]
            delta = rews[t] + gamma * v_next - vals[t]
            gae = delta + gamma * gae_lam * gae
            advs[t] = gae
        for t in range(n_t):
            ret_t = max(-1.5, min(1.5, advs[t] + vals[t]))
            for rec in env["turn_recs"][t]:
                rec["adv"] = advs[t] + rec.get("unit_credit", 0.0)
                rec["ret"] = ret_t
                transitions.append(rec)

    win_rate = round((wins + 0.5 * draws) / max(len(envs), 1), 4)
    return transitions, {"games": len(envs), "wins": wins, "draws": draws, "win_rate": win_rate}


def evaluate_h2h_mirrored(cand_params, base_params, cfg, world_seeds,
                          num_steps=8, device="cuda:1", max_turns=18, chunk_size=20):
    """Side-swapped mirrored unseen 10v10 H2H evaluation (0 first-mover bias)."""
    fw_h, fw_dk, fw_dv = cfg["bb"]["fw_heads"], cfg["bb"]["fw_dk"], cfg["bb"]["fw_dv"]
    # Build paired (ws, cand_side=0) and (ws, cand_side=1) jobs
    jobs = []
    for ws in world_seeds:
        jobs.append((int(ws), 0))
        jobs.append((int(ws), 1))

    wins = losses = draws = 0
    cand_atk = cand_dup = base_atk = base_dup = 0
    for start in range(0, len(jobs), int(chunk_size)):
        sl = jobs[start:min(start + int(chunk_size), len(jobs))]
        envs = []
        c_sides, b_sides = [], []
        for ws, cs in sl:
            rs = generate_procedural_ruleset(ws, scale="10v10")
            st = init_battle_state(rs, state_seed=ws * 13 + 7, randomize_midgame=False, mirrored=True)
            c_sides.append(cs)
            b_sides.append(1 - cs)
            envs.append({
                "rs": rs, "state": st, "done": False, "sym_cache": {},
                "ep": [
                    new_episode_fast_weights(fw_h, fw_dk, fw_dv, device=device, episode_id="h%d-%d-0" % (ws, cs)),
                    new_episode_fast_weights(fw_h, fw_dk, fw_dv, device=device, episode_id="h%d-%d-1" % (ws, cs)),
                ],
            })
        for _ in range(int(max_turns)):
            if all(e["done"] for e in envs):
                break
            ca, _ = _decode_team_batched(envs, c_sides, cand_params, cfg, num_steps=num_steps, device=device, greedy=True)
            ba, _ = _decode_team_batched(envs, b_sides, base_params, cfg, num_steps=num_steps, device=device, greedy=True)
            for i, env in enumerate(envs):
                if env["done"]:
                    continue
                cs = c_sides[i]
                ct = [a[2] for a in ca[i] if env["rs"]["cards"][a[1]]["target_side"] == "enemy"]
                bt = [a[2] for a in ba[i] if env["rs"]["cards"][a[1]]["target_side"] == "enemy"]
                cand_atk += len(ct)
                cand_dup += max(0, len(ct) - len(set(ct)))
                base_atk += len(bt)
                base_dup += max(0, len(bt) - len(set(bt)))
                nxt = resolve_turn(env["state"], env["rs"], ca[i] + ba[i])
                env["state"] = nxt
                env["ep"][cs] = _update_tier2_from_enemy(env["ep"][cs], ba[i], nxt, cfg, device)
                env["ep"][1 - cs] = _update_tier2_from_enemy(env["ep"][1 - cs], ca[i], nxt, cfg, device)
                if nxt["winner"] is not None:
                    env["done"] = True
        for i, env in enumerate(envs):
            w_id, _ = _terminal_outcome(env["state"], c_sides[i])
            if w_id == c_sides[i]:
                wins += 1
            elif w_id == -1:
                draws += 1
            else:
                losses += 1

    ng = len(jobs)
    wr = (wins + 0.5 * draws) / max(ng, 1)
    wr_c = max(0.01, min(0.99, wr))
    elo_delta = round(400.0 * math.log10(wr_c / (1.0 - wr_c)), 1)
    return {
        "games": ng, "worlds": len(world_seeds), "wins": wins, "losses": losses, "draws": draws,
        "win_rate": round(wr, 4), "elo_delta": elo_delta,
        "cand_dup_target_ratio": round(cand_dup / max(cand_atk, 1), 4),
        "base_dup_target_ratio": round(base_dup / max(base_atk, 1), 4),
    }
