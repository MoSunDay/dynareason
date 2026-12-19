"""Fast 1-Ply Lethal Lookahead + Lightweight SM-MCTS Oracle for Procedural Combat (TODO #13).

Pure functional module (zero classes; strictly <= 400 lines).
Generates high-throughput (>= 2,000 samples/sec multi-core) training samples
`(state, ruleset, pi_oracle, v_oracle, dynamics_gt)` for arbitrary unseen
procedural rulesets across 3v3 / 5v5 / 10v10.
"""

from concurrent.futures import ProcessPoolExecutor
import math
import os
import random

from dynareason.meta_combat.ruleset_gen import generate_procedural_ruleset
from dynareason.meta_combat.sim_engine import (
    estimate_action_mechanics, evaluate_state_value, init_battle_state,
    legal_actions_for_unit, resolve_turn,
)


def score_action_1ply(state, ruleset, action):
    """Exact 1-ply tactical & lethal lookahead value for one legal (uid, card, target)."""
    uid, ci, tid = action
    u = state["units"][uid]
    t = state["units"][tid]
    c = ruleset["cards"][ci]
    arch = c["archetype"]
    mech = estimate_action_mechanics(state, ruleset, action)

    val = 0.0
    if c["power_pct"] > 0.0 and t["side"] != u["side"] and t["alive"]:
        eff_hp = max(t["hp"] + t["shield"], 1.0)
        dmg_ratio = min(2.0, mech["damage"] / max(t["max_hp"], 1.0))
        val += 1.6 * dmg_ratio
        if c["target_count"] > 1:
            alive_enemies = sum(1 for x in state["units"] if x["side"] != u["side"] and x["alive"])
            val *= min(float(c["target_count"]), float(alive_enemies)) * 0.62
        if mech["lethal"]:
            val += 2.6 + 0.5 * (t["atk"] / max(u["atk"], 1.0))
            if ruleset["global_rules"]["anti_revive_tag"] in u["tags"] or c["tag"] == ruleset["global_rules"]["anti_revive_tag"]:
                val += 0.55
        if mech["counter_triggered"]:
            val += 0.75
        if mech["shield_broken"]:
            val += 0.65
        if mech["immune"]:
            val -= 1.8
        # First-strike advantage against a lethal threat
        if mech["eff_spd"] > t["spd"] and (mech["lethal"] or arch == "seal_control"):
            val += 0.55
        if arch == "seal_control" and t["sealed"] == 0:
            val += 1.25 * (t["atk"] / max(u["atk"], 1.0))
        elif arch == "rage_drain" and t["rage"] >= 35.0:
            val += 0.85
        elif arch == "self_burn_buff":
            hp_r = u["hp"] / max(u["max_hp"], 1.0)
            val += 0.45 if hp_r > 0.40 else -0.80
    elif arch == "revive_ally":
        if not t["alive"] and not t["anti_revive"]:
            val += 2.25
        else:
            val -= 1.5
    elif arch == "cleanse_unseal":
        if t["sealed"] > 0:
            val += 2.15 + (0.45 if mech["eff_spd"] > t["spd"] else 0.0)
        val += 1.1 * (mech["heal"] / max(t["max_hp"], 1.0))
    elif c["heal_pct"] > 0.0 and t["alive"]:
        missing_r = (t["max_hp"] - t["hp"]) / max(t["max_hp"], 1.0)
        eff_heal = mech["heal"] / max(t["max_hp"], 1.0)
        val += 2.2 * eff_heal * (1.8 if missing_r > 0.55 else 0.7)
        if c["is_med"] and t["med_used"] >= 2:
            val -= 0.45
    elif c["shield_pct"] > 0.0 and t["alive"]:
        hp_r = t["hp"] / max(t["max_hp"], 1.0)
        val += 1.35 * (mech["shield_add"] / max(t["max_hp"], 1.0)) * (1.6 if hp_r < 0.5 else 0.7)
    elif arch == "swap_stance":
        val += 0.75 if (u["hp"] / max(u["max_hp"], 1.0)) < 0.50 else 0.35

    # Small MP efficiency regularizer
    val -= 0.002 * c["mp_cost"]
    return val, mech


def _softmax_list(vals, temp=0.35):
    if not vals:
        return []
    inv_t = 1.0 / max(float(temp), 1e-4)
    m = max(vals)
    exps = [math.exp(max(-40.0, (v - m) * inv_t)) for v in vals]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


def greedy_team_actions(state, ruleset, side, rng=None, noise=0.0):
    """Select fast 1-ply joint actions for all alive units on `side`."""
    acts = []
    for u in state["units"]:
        if u["side"] != side or not u["alive"]:
            continue
        leg = legal_actions_for_unit(state, ruleset, u["uid"])
        if not leg:
            continue
        best_a = leg[0]
        best_v = -1e9
        for a in leg:
            v, _ = score_action_1ply(state, ruleset, a)
            if noise > 0.0 and rng is not None:
                v += rng.uniform(-noise, noise)
            if v > best_v:
                best_v = v
                best_a = a
        acts.append(best_a)
    return acts


def random_team_actions(state, ruleset, side, rng):
    acts = []
    for u in state["units"]:
        if u["side"] != side or not u["alive"]:
            continue
        leg = legal_actions_for_unit(state, ruleset, u["uid"])
        if leg:
            acts.append(rng.choice(leg))
    return acts


def compute_oracle_sample(state, ruleset, actor_uid=None, temp=0.35):
    """Generate a single fast 1-ply Oracle sample with soft policy, V(s), and dynamics GT."""
    if actor_uid is None:
        alive0 = [u["uid"] for u in state["units"] if u["side"] == 0 and u["alive"]]
        actor_uid = alive0[0] if alive0 else 0
    legal = legal_actions_for_unit(state, ruleset, actor_uid)
    if not legal:
        return None

    scores = []
    dynamics_gt = []
    for a in legal:
        v, mech = score_action_1ply(state, ruleset, a)
        scores.append(v)
        dynamics_gt.append(mech)
    pi = _softmax_list(scores, temp=temp)
    best_i = max(range(len(scores)), key=lambda i: scores[i])
    v_oracle = evaluate_state_value(state, side=state["units"][actor_uid]["side"])
    return {
        "world_seed": ruleset["seed"],
        "scale": ruleset["scale"],
        "actor_uid": actor_uid,
        "legal_actions": legal,
        "pi_oracle": pi,
        "action_scores": scores,
        "best_idx": best_i,
        "best_action": legal[best_i],
        "v_oracle": v_oracle,
        "tactic_family": dynamics_gt[best_i]["tactic_family"],
        "dynamics_gt": dynamics_gt,
    }


def sm_mcts_oracle(state, ruleset, actor_uid, n_sims=24, rollout_depth=2, seed=0):
    """Lightweight Simultaneous-Move MCTS Oracle for deeper tactical verification."""
    rng = random.Random(int(seed) * 131 + int(actor_uid) * 17)
    side = state["units"][actor_uid]["side"]
    legal = legal_actions_for_unit(state, ruleset, actor_uid)
    if not legal:
        return None
    k = len(legal)
    # Pre-score with 1-ply prior to focus simulations on top candidates
    priors = [score_action_1ply(state, ruleset, a) for a in legal]
    base_allies = [a for a in greedy_team_actions(state, ruleset, side) if a[0] != actor_uid]
    base_enemies = greedy_team_actions(state, ruleset, 1 - side)

    visits = [0] * k
    val_sum = [0.0] * k
    c_puct = 1.2
    prior_p = _softmax_list([p[0] for p in priors], temp=0.6)

    for sim in range(int(n_sims)):
        if sim < k:
            idx = sim
        else:
            tot = float(sim)
            best_u = -1e9
            idx = 0
            for i in range(k):
                q = val_sum[i] / max(visits[i], 1)
                u_val = q + c_puct * prior_p[i] * math.sqrt(tot) / (1.0 + visits[i])
                if u_val > best_u:
                    best_u = u_val
                    idx = i
        # Resolve simultaneous turn with noisy opponent response + short greedy rollout
        opp_acts = base_enemies if (sim % 2 == 0) else greedy_team_actions(state, ruleset, 1 - side, rng=rng, noise=0.35)
        nxt = resolve_turn(state, ruleset, base_allies + [legal[idx]] + opp_acts)
        for _ in range(int(rollout_depth) - 1):
            if nxt["winner"] is not None:
                break
            a0 = greedy_team_actions(nxt, ruleset, 0)
            a1 = greedy_team_actions(nxt, ruleset, 1)
            nxt = resolve_turn(nxt, ruleset, a0 + a1)
        v = evaluate_state_value(nxt, side=side)
        visits[idx] += 1
        val_sum[idx] += v

    q_vals = [val_sum[i] / max(visits[i], 1) for i in range(k)]
    pi = _softmax_list(q_vals, temp=0.18)
    best_i = max(range(k), key=lambda i: (q_vals[i], priors[i][0]))
    return {
        "actor_uid": actor_uid,
        "legal_actions": legal,
        "pi_oracle": pi,
        "q_values": q_vals,
        "best_idx": best_i,
        "best_action": legal[best_i],
        "v_oracle": q_vals[best_i],
        "dynamics_gt": [p[1] for p in priors],
        "tactic_family": priors[best_i][1]["tactic_family"],
    }


def _worker_generate_batch(args):
    base_seed, count, scale = args
    out = []
    # Reuse each freshly generated ruleset across 4 midgame tactical states for efficiency
    n_worlds = max(1, (int(count) + 3) // 4)
    produced = 0
    for wi in range(n_worlds):
        rs = generate_procedural_ruleset(int(base_seed) + wi, scale=scale)
        for si in range(4):
            if produced >= count:
                break
            st = init_battle_state(rs, state_seed=si * 97 + wi, randomize_midgame=True)
            alive0 = [u["uid"] for u in st["units"] if u["side"] == 0 and u["alive"]]
            uid = alive0[si % len(alive0)]
            sample = compute_oracle_sample(st, rs, actor_uid=uid)
            if sample is not None:
                out.append(sample)
                produced += 1
    return out


def batch_generate_oracle_samples(n_samples=2000, scale="5v5", base_seed=10000, workers=16):
    """Multi-core parallel procedural Oracle sample generator (>= 2,000 samples/sec)."""
    w_n = max(1, min(int(workers), os.cpu_count() or 1))
    if n_samples < 64 or w_n == 1:
        return _worker_generate_batch((base_seed, n_samples, scale))
    per = (int(n_samples) + w_n - 1) // w_n
    jobs = []
    rem = int(n_samples)
    for wi in range(w_n):
        cnt = min(per, rem)
        if cnt <= 0:
            break
        jobs.append((int(base_seed) + wi * 100000, cnt, scale))
        rem -= cnt
    samples = []
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for chunk in ex.map(_worker_generate_batch, jobs):
            samples.extend(chunk)
    return samples
