"""
Paired Common Random Numbers (CRN) A/B Gatekeeper (`utils/paired_ab.py`).

Evaluates a baseline arm and a candidate arm on IDENTICAL seeds and ruler rotations
in BOTH `sim/tournament_lab.py` (multi-ruler 4P mixed lobby) and `sim/field_env.py`
(`FieldLobbyEnv` vs real human boards). Reports paired trophy deltas, 95% confidence
intervals, and exact McNemar discordant sign-test p-values (inspired by
`dd2/paired_audit.py`).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from statistics import NormalDist

from config.strategy_weights import CHAMPION_WEIGHTS
from core.expectimax_planner import ExpectimaxConfig, ExpectimaxPlanner
from sim.field_env import FieldLobbyEnv, SUPPORTED_RULERS
from sim.tournament_lab import play_4player_lobby

_NORM = NormalDist()


def _exact_one_sided_sign_p(wins: int, losses: int) -> float:
    """Exact binomial P(X >= wins) for X ~ Bin(wins + losses, 0.5)."""
    n = wins + losses
    if n <= 0:
        return 1.0
    if wins <= 0:
        return 1.0
    # Use log-space / exact comb safely
    if n <= 1000:
        total = sum(math.comb(n, k) for k in range(wins, n + 1))
        return float(total) / float(1 << n)
    # Normal continuity approximation for very large discordant counts
    z = (wins - 0.5 * n - 0.5) / math.sqrt(0.25 * n)
    return 1.0 - _NORM.cdf(z)


def compute_paired_stats(base_rows: list[dict], cand_rows: list[dict]) -> dict:
    """Compute paired CRN statistics from two equal-length result lists."""
    n = len(base_rows)
    if n == 0 or len(cand_rows) != n:
        raise ValueError(f"Paired rows mismatch: base={len(base_rows)}, cand={len(cand_rows)}")

    diffs = []
    for b, c in zip(base_rows, cand_rows):
        if b["seed"] != c["seed"]:
            raise ValueError(f"CRN seed mismatch: {b['seed']} != {c['seed']}")
        diffs.append(float(c["trophies"]) - float(b["trophies"]))

    base_troph = sum(float(r["trophies"]) for r in base_rows) / n
    cand_troph = sum(float(r["trophies"]) for r in cand_rows) / n
    delta_troph = sum(diffs) / n
    if n > 1:
        var = sum((d - delta_troph) ** 2 for d in diffs) / (n - 1)
        se = math.sqrt(max(0.0, var) / n)
    else:
        se = 0.0
    ci95_low = delta_troph - 1.96 * se
    ci95_high = delta_troph + 1.96 * se
    z = (delta_troph / se) if se > 1e-12 else 0.0
    p_two = 2.0 * (1.0 - _NORM.cdf(abs(z))) if se > 1e-12 else 1.0

    def _top_k(k: int) -> dict:
        b_cnt = sum(1 for r in base_rows if r["place"] <= k)
        c_cnt = sum(1 for r in cand_rows if r["place"] <= k)
        gain = sum(1 for b, c in zip(base_rows, cand_rows) if c["place"] <= k < b["place"])
        loss = sum(1 for b, c in zip(base_rows, cand_rows) if b["place"] <= k < c["place"])
        delta = (c_cnt - b_cnt) / n
        disc = gain + loss
        se_k = math.sqrt(max(0.0, (disc / n - delta * delta) / max(1, n - 1)))
        return {
            "base_rate": round(b_cnt / n, 4),
            "cand_rate": round(c_cnt / n, 4),
            "delta": round(delta, 4),
            "gain": gain,
            "loss": loss,
            "lower95": round(delta - 1.645 * se_k, 4),
            "exact_p_one_sided": round(_exact_one_sided_sign_p(gain, loss), 4),
        }

    top1 = _top_k(1)
    top2 = _top_k(2)
    base_place = sum(float(r["place"]) for r in base_rows) / n
    cand_place = sum(float(r["place"]) for r in cand_rows) / n

    per_ruler = {}
    if all("ruler" in r for r in base_rows):
        rulers_seen = sorted({str(r["ruler"]) for r in base_rows})
        for rl in rulers_seen:
            b_rl = [r for r in base_rows if str(r["ruler"]) == rl]
            c_rl = [r for r in cand_rows if str(r["ruler"]) == rl]
            nr = len(b_rl)
            if nr == 0 or len(c_rl) != nr:
                continue
            bt = sum(float(r["trophies"]) for r in b_rl) / nr
            ct = sum(float(r["trophies"]) for r in c_rl) / nr
            per_ruler[rl] = {
                "n": nr,
                "base_trophies": round(bt, 3),
                "cand_trophies": round(ct, 3),
                "delta_trophies": round(ct - bt, 3),
                "base_top1": round(sum(1 for r in b_rl if r["place"] == 1) / nr, 4),
                "cand_top1": round(sum(1 for r in c_rl if r["place"] == 1) / nr, 4),
                "base_top2": round(sum(1 for r in b_rl if r["place"] <= 2) / nr, 4),
                "cand_top2": round(sum(1 for r in c_rl if r["place"] <= 2) / nr, 4),
            }

    return {
        "n": n,
        "base_trophies": round(base_troph, 3),
        "cand_trophies": round(cand_troph, 3),
        "delta_trophies": round(delta_troph, 3),
        "se_trophies": round(se, 3),
        "ci95": [round(ci95_low, 3), round(ci95_high, 3)],
        "z_score": round(z, 3),
        "p_two_sided": round(p_two, 4),
        "base_place": round(base_place, 3),
        "cand_place": round(cand_place, 3),
        "top1": top1,
        "top2": top2,
        "per_ruler": per_ruler,
        "strict_win": bool(delta_troph > 0.0 and ci95_low > 0.0 and top2["lower95"] > -0.03),
    }


def make_expectimax_factory(
    expectimax_config: ExpectimaxConfig | None = None,
    weights=CHAMPION_WEIGHTS,
    *,
    surrogate_path: str | None = None,
    value_net_path: str | None = None,
    policy_net_path: str | None = None,
):
    """Return a multi-ruler `planner_factory(ruler_id)` for CRN comparisons."""
    from core.combat_surrogate import DEFAULT_SURROGATE_PATH

    s_path = surrogate_path if surrogate_path is not None else DEFAULT_SURROGATE_PATH

    def _factory(ruler_id: str, *_args, **_kwargs):
        return ExpectimaxPlanner(
            None,
            None,
            ruler_id=ruler_id,
            weights=weights,
            expectimax_config=expectimax_config,
            surrogate_path=s_path,
            value_net_path=value_net_path,
            policy_net_path=policy_net_path,
        )
    return _factory


def run_paired_tournament_ab(
    seeds,
    base_factory,
    cand_factory,
    *,
    rulers=SUPPORTED_RULERS,
    weights=CHAMPION_WEIGHTS,
    opponent_mode="mixed",
    match_modifier="none",
    modifiers=None,
    use_fastfight: bool = False,
) -> dict:
    """Run strictly paired CRN A/B across `sim/tournament_lab.py` multi-ruler lobbies."""
    base_rows = []
    cand_rows = []
    ruler_list = tuple(rulers)
    mod_list = tuple(modifiers) if modifiers else None
    for idx, s in enumerate(seeds):
        r = ruler_list[idx % len(ruler_list)]
        mod = mod_list[idx % len(mod_list)] if mod_list else match_modifier
        b_res = play_4player_lobby(
            seed=int(s),
            candidate_weights=weights,
            candidate_ruler=r,
            candidate_planner_factory=lambda _w, _r=r: base_factory(_r),
            opponent_mode=opponent_mode,
            match_modifier=mod,
            scouting_mode="fair_symmetric",
            use_fastfight=use_fastfight,
        )
        c_res = play_4player_lobby(
            seed=int(s),
            candidate_weights=weights,
            candidate_ruler=r,
            candidate_planner_factory=lambda _w, _r=r: cand_factory(_r),
            opponent_mode=opponent_mode,
            match_modifier=mod,
            scouting_mode="fair_symmetric",
            use_fastfight=use_fastfight,
        )
        base_rows.append({"seed": int(s), "ruler": r, "modifier": mod, "place": b_res["place"], "trophies": b_res["trophies"]})
        cand_rows.append({"seed": int(s), "ruler": r, "modifier": mod, "place": c_res["place"], "trophies": c_res["trophies"]})
    return compute_paired_stats(base_rows, cand_rows)


def run_paired_field_ab(
    seeds,
    base_factory,
    cand_factory,
    *,
    rulers=SUPPORTED_RULERS,
    weights=CHAMPION_WEIGHTS,
    split="all",
    execution_noise=True,
    scout_noise=True,
    match_modifier="none",
    modifiers=None,
    field_path=None,
    base_env_kwargs=None,
    cand_env_kwargs=None,
) -> dict:
    """Run strictly paired CRN A/B across `FieldLobbyEnv` (1 hero vs 3 real human boards)."""
    base_rows = []
    cand_rows = []
    ruler_list = tuple(rulers)
    mod_list = tuple(modifiers) if modifiers else None
    b_kw = dict(base_env_kwargs or {})
    c_kw = dict(cand_env_kwargs or {})
    if field_path is not None:
        b_kw.setdefault("path", str(field_path))
        c_kw.setdefault("path", str(field_path))
    for idx, s in enumerate(seeds):
        r = ruler_list[idx % len(ruler_list)]
        mod = mod_list[idx % len(mod_list)] if mod_list else match_modifier
        b_out = FieldLobbyEnv(
            seed=int(s),
            hero_ruler=r,
            planner_factory=base_factory,
            weights=weights,
            match_modifier=mod,
            split=split,
            execution_noise=execution_noise,
            scout_noise=scout_noise,
            **b_kw,
        ).run_match()
        c_out = FieldLobbyEnv(
            seed=int(s),
            hero_ruler=r,
            planner_factory=cand_factory,
            weights=weights,
            match_modifier=mod,
            split=split,
            execution_noise=execution_noise,
            scout_noise=scout_noise,
            **c_kw,
        ).run_match()
        base_rows.append(b_out)
        cand_rows.append(c_out)
    return compute_paired_stats(base_rows, cand_rows)


def run_lot3_ab_matrix(seeds, split="all", include_last_look=True) -> dict:
    """Evaluate every Lot 3 AI brick individually & combined against Stockfish P5 baseline."""
    from dataclasses import replace
    import os

    from core.expectimax_planner import DEFAULT_EXPECTIMAX_CONFIG
    from core.placement_solver import last_look_optimize

    base_f = make_expectimax_factory(DEFAULT_EXPECTIMAX_CONFIG)
    report = {"n_seeds": len(seeds), "split": split, "bricks": {}}

    # 1. MT_RUST_LOOKAHEAD
    cfg_look = replace(DEFAULT_EXPECTIMAX_CONFIG, enable_mc_shop_lookahead=True, mc_lookahead_samples=16)
    f_look = make_expectimax_factory(cfg_look)
    report["bricks"]["MT_RUST_LOOKAHEAD"] = {
        "tournament": run_paired_tournament_ab(seeds, base_f, f_look),
        "field": run_paired_field_ab(seeds, base_f, f_look, split=split),
    }

    # 2. MT_UNCONDITIONAL_3STAR
    cfg_3s = replace(DEFAULT_EXPECTIMAX_CONFIG, enable_unconditional_3star=True)
    f_3s = make_expectimax_factory(cfg_3s)
    report["bricks"]["MT_UNCONDITIONAL_3STAR"] = {
        "tournament": run_paired_tournament_ab(seeds, base_f, f_3s),
        "field": run_paired_field_ab(seeds, base_f, f_3s, split=split),
    }

    # 3. MT_BELIEF_1V1_DENIAL
    cfg_den = replace(DEFAULT_EXPECTIMAX_CONFIG, enable_belief_1v1_denial=True)
    f_den = make_expectimax_factory(cfg_den)
    report["bricks"]["MT_BELIEF_1V1_DENIAL"] = {
        "tournament": run_paired_tournament_ab(seeds, base_f, f_den),
        "field": run_paired_field_ab(seeds, base_f, f_den, split=split),
    }

    # 4. MT_HUMAN_ROW_PRIORS (2D placement in FieldLobbyEnv)
    b_rows, c_rows = [], []
    prev_hr = os.environ.get("MT_HUMAN_ROW_PRIORS")
    try:
        for idx, s in enumerate(seeds):
            r = SUPPORTED_RULERS[idx % len(SUPPORTED_RULERS)]
            os.environ["MT_HUMAN_ROW_PRIORS"] = "0"
            b_rows.append(FieldLobbyEnv(seed=int(s), hero_ruler=r, planner_factory=base_f, split=split).run_match())
            os.environ["MT_HUMAN_ROW_PRIORS"] = "1"
            c_rows.append(FieldLobbyEnv(seed=int(s), hero_ruler=r, planner_factory=base_f, split=split).run_match())
    finally:
        if prev_hr is None:
            os.environ.pop("MT_HUMAN_ROW_PRIORS", None)
        else:
            os.environ["MT_HUMAN_ROW_PRIORS"] = prev_hr
    report["bricks"]["MT_HUMAN_ROW_PRIORS"] = {
        "field": compute_paired_stats(b_rows, c_rows),
    }

    # 5. MT_LAST_LOOK (item carrier + formation search in FieldLobbyEnv)
    if include_last_look:
        def _ll_fn(sp, opp, mod, ll_seed):
            return last_look_optimize(
                sp, opp, match_modifier=mod, seed=ll_seed, quick_seeds=2, verify_seeds=4, max_moves=1
            )
        report["bricks"]["MT_LAST_LOOK"] = {
            "field": run_paired_field_ab(
                seeds,
                base_f,
                base_f,
                split=split,
                base_env_kwargs={"use_last_look": False},
                cand_env_kwargs={"use_last_look": True, "last_look_fn": _ll_fn},
            )
        }

    # 6. COMBINED (all Lot 3 bricks together vs baseline P5)
    cfg_comb = replace(
        DEFAULT_EXPECTIMAX_CONFIG,
        enable_mc_shop_lookahead=True,
        mc_lookahead_samples=16,
        enable_unconditional_3star=True,
        enable_belief_1v1_denial=True,
    )
    f_comb = make_expectimax_factory(cfg_comb)
    comb_entry = {
        "tournament": run_paired_tournament_ab(seeds, base_f, f_comb),
    }
    if include_last_look:
        def _ll_comb(sp, opp, mod, ll_seed):
            return last_look_optimize(
                sp, opp, match_modifier=mod, seed=ll_seed, quick_seeds=2, verify_seeds=4, max_moves=1
            )
        comb_entry["field"] = run_paired_field_ab(
            seeds,
            base_f,
            f_comb,
            split=split,
            base_env_kwargs={"use_last_look": False},
            cand_env_kwargs={"use_last_look": True, "last_look_fn": _ll_comb},
        )
    else:
        comb_entry["field"] = run_paired_field_ab(seeds, base_f, f_comb, split=split)
    report["bricks"]["COMBINED_ALL"] = comb_entry

    return report


def main():
    parser = argparse.ArgumentParser(description="Paired CRN A/B Gatekeeper for Merge Tactics Bot")
    parser.add_argument("--env", choices=("tournament", "field", "both"), default="both")
    parser.add_argument("--seeds", type=int, default=60)
    parser.add_argument("--seed-start", type=int, default=40000)
    parser.add_argument("--split", choices=("all", "dev", "check"), default="all")
    parser.add_argument("--lot3-ab", action="store_true", help="Run full Lot 3 per-brick CRN A/B matrix")
    parser.add_argument("--skip-last-look", action="store_true")
    args = parser.parse_args()

    seeds = list(range(args.seed_start, args.seed_start + args.seeds))
    if args.lot3_ab:
        report = run_lot3_ab_matrix(seeds, split=args.split, include_last_look=not args.skip_last_look)
        print(json.dumps(report, indent=2))
        return
    base_f = make_expectimax_factory()
    report = {"seeds": args.seeds, "seed_start": args.seed_start}
    if args.env in ("tournament", "both"):
        report["tournament_lab"] = run_paired_tournament_ab(seeds, base_f, base_f)
    if args.env in ("field", "both"):
        report["field_env"] = run_paired_field_ab(seeds, base_f, base_f, split=args.split)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
