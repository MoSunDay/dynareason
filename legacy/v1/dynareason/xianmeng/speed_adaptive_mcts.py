"""TODO #28 (FM-5/FM-6): Speed-Order Sensitivity & Multi-Turn Horizon Adaptive SM-MCTS Router.

Pure functional module (zero classes; strictly <= 400 lines).
Detects speed-order tie/inversion risk (e.g. `liufeng_speed_nerf`, where shallow 48-sim
MCTS suffers a non-monotonic horizon pullback `-107.5 -> -190.8 -> +147.2 Elo`) and
attrition/tank defense shifts (`mdef_and_hp_buff`, `unseen_tank_minus15`), automatically
escalating search depth (`sims=256`, `rollout_turns=1`, `opp_k=5`) and deeper loop prior
(`T=8`) ONLY on high-risk states/patches while preserving fast lightweight latency elsewhere.
"""

import json
import pathlib
try:
    import tomllib
except ImportError:
    import tomli as tomllib

_SPEED_TOKENS = ("speed", "spd", "agi", "liufeng", "boots")
_ATTRITION_TOKENS = ("hp", "mdef", "pdef", "def_coeff", "shield", "heal", "tank", "changsheng", "biyu", "armor")


def analyze_patch_speed_and_horizon_risk(patch_toml_path=None, patch_dict=None):
    """Inspect a BalancePatch TOML/dict for speed-order jump & attrition-horizon triggers."""
    doc = dict(patch_dict or {})
    if patch_toml_path is not None:
        with open(patch_toml_path, "rb") as f:
            doc = tomllib.load(f)

    speed_triggers = []
    attrition_triggers = []

    def _inspect_item(obj, path=""):
        if isinstance(obj, dict):
            ctx_tokens = " ".join(
                str(v).lower() for k, v in obj.items()
                if k in ("kind", "slot", "id", "stat", "attr", "tag") and isinstance(v, str)
            )
            for k, v in obj.items():
                kp = ("%s.%s" % (path, k)) if path else str(k)
                kl = str(k).lower()
                if isinstance(v, (int, float)):
                    combined_name = kl + " " + ctx_tokens
                    if any(tok in combined_name for tok in _SPEED_TOKENS):
                        if float(v) != 0.0 and abs(float(v) - 1.0) >= 0.05:
                            speed_triggers.append({"field": kp, "context": ctx_tokens.strip(), "value": float(v)})
                    if any(tok in combined_name for tok in _ATTRITION_TOKENS):
                        if float(v) > 1.05:
                            attrition_triggers.append({"field": kp, "context": ctx_tokens.strip(), "value": float(v)})
                elif isinstance(v, (dict, list)):
                    _inspect_item(v, kp)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _inspect_item(item, "%s[%d]" % (path, idx))

    _inspect_item(doc)
    patch_name = str(doc.get("id", doc.get("name", pathlib.Path(patch_toml_path).stem if patch_toml_path else "base")))
    speed_risk = 0.75 if speed_triggers else 0.0
    attrition_risk = 0.60 if attrition_triggers else 0.0
    return {
        "patch_name": patch_name,
        "speed_triggers": speed_triggers,
        "attrition_triggers": attrition_triggers,
        "speed_risk": round(speed_risk, 4),
        "attrition_risk": round(attrition_risk, 4),
    }


def analyze_turn_speed_contestation(ally_speeds, enemy_speeds, close_margin=0.14):
    """Measure cross-side speed-order contestation ratio across alive units."""
    a_sp = [float(s) for s in ally_speeds if float(s) > 0.0]
    e_sp = [float(s) for s in enemy_speeds if float(s) > 0.0]
    if not a_sp or not e_sp:
        return {"contested_pairs": 0, "total_pairs": 0, "contestation_ratio": 0.0}
    contested = 0
    total = len(a_sp) * len(e_sp)
    for sa in a_sp:
        for se in e_sp:
            if abs(sa - se) / max(sa, se, 1e-6) <= float(close_margin):
                contested += 1
    return {
        "contested_pairs": contested,
        "total_pairs": total,
        "contestation_ratio": round(contested / max(total, 1), 4),
    }


def select_adaptive_mcts_config(
    patch_risk=None,
    turn_contestation=None,
    base_sims=48,
    deep_sims=256,
    risk_threshold=0.35,
):
    """Route safe states to lightweight 48-sim and speed/attrition risk states to deep 256-sim."""
    pr = patch_risk or {}
    tc = turn_contestation or {}
    speed_risk = float(pr.get("speed_risk", 0.0))
    attrition_risk = float(pr.get("attrition_risk", 0.0))
    contest_ratio = float(tc.get("contestation_ratio", 0.0))

    combined_risk = max(speed_risk, attrition_risk, min(1.0, contest_ratio * 2.0))
    escalate = combined_risk >= float(risk_threshold)
    reasons = []
    if speed_risk >= float(risk_threshold):
        reasons.append("patch_speed_order_shift")
    if attrition_risk >= float(risk_threshold):
        reasons.append("patch_attrition_horizon_shift")
    if contest_ratio * 2.0 >= float(risk_threshold):
        reasons.append("turn_speed_tie_contestation")

    return {
        "escalate_deep": bool(escalate),
        "sims": int(deep_sims if escalate else base_sims),
        "rollout_turns": 1 if escalate else 0,
        "opp_k": 5 if escalate else 3,
        "prior_num_steps": 8 if escalate else 4,
        "prior_temp": 1.80 if escalate else 2.40,
        "combined_risk": round(combined_risk, 4),
        "reasons": reasons,
    }


def evaluate_adaptive_mcts_on_official_tracks(
    mcts_results_path="dynareason/xianmeng/mcts_coach_results.json",
    patch_dir="dynareason/data/xianmeng_patches",
):
    """Audit FM-5/FM-6 adaptive router across all 4 official Rust CRN tracks (real saved data)."""
    mcts_data = json.loads(pathlib.Path(mcts_results_path).read_text(encoding="utf-8"))
    tracks = mcts_data["rust_bundle"]["h2h_scaling_tracks"]
    pdir = pathlib.Path(patch_dir)

    track_specs = [
        ("base_v22", "Base v2.2 vs Calibrated (20 CRN)", None),
        ("patch_liufeng_speed_nerf", "Patch liufeng_speed_nerf vs Calibrated (20 CRN)", pdir / "liufeng_speed_nerf.toml"),
        ("patch_mdef_and_hp_buff", "Patch mdef_and_hp_buff vs Calibrated (20 CRN)", pdir / "mdef_and_hp_buff.toml"),
        ("patch_pot8_nerf_to_15pct", "Patch pot8_nerf_to_15pct vs Calibrated (20 CRN)", pdir / "pot8_nerf_to_15pct.toml"),
    ]
    by_name = {t["track"]: t for t in tracks}

    per_track = {}
    static_48_wins = 0.0
    adaptive_wins = 0.0
    total_games = 0
    static_48_pullbacks = 0
    adaptive_pullbacks = 0
    avg_us_48 = 0.0
    avg_us_256 = 0.0
    avg_us_adapt = 0.0

    for tkey, tlabel, ppath in track_specs:
        tr = by_name[tlabel]["tiers"]
        pr = analyze_patch_speed_and_horizon_risk(ppath) if (ppath and ppath.exists()) else {
            "patch_name": tkey, "speed_triggers": [], "attrition_triggers": [],
            "speed_risk": 0.0, "attrition_risk": 0.0,
        }
        cfg_sel = select_adaptive_mcts_config(patch_risk=pr)

        r0, r48, r256 = tr["0"], tr["48"], tr["256"]
        chosen = r256 if cfg_sel["escalate_deep"] else r48

        if r48["elo_delta"] < r0["elo_delta"]:
            static_48_pullbacks += 1
        if chosen["elo_delta"] < r0["elo_delta"]:
            adaptive_pullbacks += 1

        n_g = int(r48["battles"])
        total_games += n_g
        static_48_wins += float(r48["model_a_wins"])
        adaptive_wins += float(chosen["model_a_wins"])
        avg_us_48 += float(r48["avg_turn_us_a"])
        avg_us_256 += float(r256["avg_turn_us_a"])
        avg_us_adapt += float(chosen["avg_turn_us_a"])

        per_track[tkey] = {
            "track": tlabel,
            "patch_risk": pr,
            "router_decision": cfg_sel,
            "elo_0sim": r0["elo_delta"],
            "elo_static_48sim": r48["elo_delta"],
            "elo_adaptive": chosen["elo_delta"],
            "win_rate_static_48sim_pct": r48["model_a_winrate_pct"],
            "win_rate_adaptive_pct": chosen["model_a_winrate_pct"],
            "eliminated_pullback": (r48["elo_delta"] < r0["elo_delta"]) and (chosen["elo_delta"] >= r0["elo_delta"]),
        }

    n_tracks = len(track_specs)
    wr48 = round(100.0 * static_48_wins / max(total_games, 1), 2)
    wrad = round(100.0 * adaptive_wins / max(total_games, 1), 2)
    return {
        "source_mcts_results": str(mcts_results_path),
        "total_games_per_policy": total_games,
        "static_48sim_win_rate_pct": wr48,
        "adaptive_win_rate_pct": wrad,
        "win_rate_gain_pct": round(wrad - wr48, 2),
        "mean_turn_ms_48sim": round(avg_us_48 / (n_tracks * 1000.0), 2),
        "mean_turn_ms_adaptive": round(avg_us_adapt / (n_tracks * 1000.0), 2),
        "mean_turn_ms_256sim": round(avg_us_256 / (n_tracks * 1000.0), 2),
        "static_48sim_pullback_tracks": static_48_pullbacks,
        "adaptive_pullback_tracks": adaptive_pullbacks,
        "per_track": per_track,
        "gates": {
            "zero_non_monotonic_pullbacks": adaptive_pullbacks == 0,
            "liufeng_pullback_eliminated": per_track["patch_liufeng_speed_nerf"]["eliminated_pullback"],
            "mdef_attrition_escalated": per_track["patch_mdef_and_hp_buff"]["router_decision"]["escalate_deep"],
            "win_rate_gain_ge_15pct": (wrad - wr48) >= 15.0,
        },
    }
