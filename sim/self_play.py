"""
Evolutionary Self-Play & Hall-of-Fame optimizer (P3) on `sim/tournament_lab.py`.

Features:
- Vectorizes a 23-gene genome spanning:
    1. `StrategyWeights` (economy, scoring, Royale King curve, All-In thresholds)
    2. `TurnSearchConfig` (pool odds tie-break)
    3. `PowerWeights` (`combat_power()` board-selection weights: stars, synergy, cost, tier)
- Multi-core evaluation via `ProcessPoolExecutor` (Windows-safe `--workers`).
- Exact gene diff logging (`format_genome_diff`) for every holdout comparison.
- Strict promotion gate: beats incumbent on unseen held-out seeds with paired
  `z >= min_z` AND suffers no severe regression against the Hall of Fame.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from config.quest_rewards import REWARD_TIERS
from config.strategy_weights import CHAMPION_WEIGHTS, StrategyWeights
from config.unit_roles import DEFAULT_POWER_WEIGHTS, PowerWeights
from core.turn_search import DEFAULT_SEARCH_CONFIG, TurnSearchConfig, TurnSearchPlanner
from sim.tournament_lab import (
    OpponentArchetype,
    evaluate_config,
    opponent_archetypes,
    paired_z_score,
)

DEFAULT_HOF_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hall_of_fame.json")

# (group, field_name, lo, hi, sigma, is_int)
GENOME_SPEC = (
    # StrategyWeights (17 genes)
    ("w", "w_threshold", 6.0, 18.0, 1.5, False),
    ("w", "w_threshold_4_mult", 1.0, 2.8, 0.3, False),
    ("w", "w_carry_link", 1.0, 6.0, 0.7, False),
    ("w", "w_board_link", 0.2, 3.5, 0.4, False),
    ("w", "w_plan", 0.0, 4.0, 0.6, False),
    ("w", "w_tier", 0.4, 3.5, 0.45, False),
    ("w", "w_cost_penalty", -0.5, 0.8, 0.15, False),
    ("w", "w_goblin_econ", 0.0, 8.0, 1.0, False),
    ("w", "min_new_score", 1.0, 6.0, 0.7, False),
    ("w", "mid_game_reserve", 0, 5, 1.0, True),
    ("w", "late_game_round", 4, 7, 1.0, True),
    ("w", "all_in_hp_threshold", 2, 6, 1.0, True),
    ("w", "max_cycle_buys", 2, 9, 1.2, True),
    ("w", "rich_high_cost_mid", 5, 12, 1.2, True),
    ("w", "rich_high_cost_late", 3, 9, 1.0, True),
    ("w", "rk_pivot_elixir", 7, 15, 1.5, True),
    ("w", "chase_3star_bonus", -1.0, 3.0, 0.6, False),
    # TurnSearchConfig (1 gene)
    ("s", "odds_tiebreak_weight", 0.0, 18.0, 2.5, False),
    # PowerWeights (6 genes — attacks board-fielding ceiling!)
    ("p", "star2_power", 30.0, 80.0, 7.0, False),
    ("p", "star3_power", 80.0, 180.0, 14.0, False),
    ("p", "synergy_weight", 5.0, 35.0, 4.0, False),
    ("p", "cost_weight", 0.0, 12.0, 1.5, False),
    ("p", "tier_weight", 0.2, 2.5, 0.35, False),
    ("p", "carry_link_weight", 0.0, 8.0, 1.2, False),
)


def _clamp(val, lo, hi, is_int):
    v = max(lo, min(hi, val))
    return int(round(v)) if is_int else round(float(v), 4)


def genome_from_configs(weights, search_cfg, power_weights=None):
    """Flatten `(StrategyWeights, TurnSearchConfig, PowerWeights)` into a list."""
    pw = power_weights if power_weights is not None else DEFAULT_POWER_WEIGHTS
    src = {"w": asdict(weights), "s": asdict(search_cfg), "p": asdict(pw)}
    return [src[grp][field] for grp, field, *_ in GENOME_SPEC]


def configs_from_genome(
    genome,
    base_weights=CHAMPION_WEIGHTS,
    base_search=DEFAULT_SEARCH_CONFIG,
    base_power=DEFAULT_POWER_WEIGHTS,
):
    """Rebuild `(StrategyWeights, TurnSearchConfig, PowerWeights)` from a genome."""
    w_upd, s_upd, p_upd = {}, {}, {}
    for val, (grp, field, lo, hi, _, is_int) in zip(genome, GENOME_SPEC):
        clean = _clamp(val, lo, hi, is_int)
        if grp == "w":
            w_upd[field] = clean
        elif grp == "s":
            s_upd[field] = clean
        else:
            p_upd[field] = clean
    return (
        replace(base_weights, **w_upd),
        replace(base_search, **s_upd),
        replace(base_power, **p_upd),
    )


def format_genome_diff(old_genome, new_genome):
    """Return list of human-readable gene diffs (`group.field: old -> new`)."""
    diffs = []
    for old_v, new_v, (grp, field, _, _, _, is_int) in zip(old_genome, new_genome, GENOME_SPEC):
        if is_int:
            if int(old_v) != int(new_v):
                diffs.append(f"{grp}.{field}: {int(old_v)} -> {int(new_v)}")
        elif abs(float(old_v) - float(new_v)) > 1e-4:
            diffs.append(f"{grp}.{field}: {float(old_v):.3f} -> {float(new_v):.3f}")
    return diffs


def mutate_genome(genome, rng, scale=1.0):
    """Generate one sparse Gaussian-mutated child genome inside bounds."""
    child = list(genome)
    mutated_any = False
    for idx, (_, _, lo, hi, sigma, is_int) in enumerate(GENOME_SPEC):
        if rng.random() < 0.35:
            step = rng.gauss(0.0, sigma * scale)
            if is_int and abs(step) < 0.5:
                step = 1.0 if step >= 0 else -1.0
            child[idx] = _clamp(child[idx] + step, lo, hi, is_int)
            mutated_any = True
    if not mutated_any:
        idx = rng.randrange(len(GENOME_SPEC))
        _, _, lo, hi, sigma, is_int = GENOME_SPEC[idx]
        step = rng.choice((-1.0, 1.0)) * (1.0 if is_int else sigma * scale)
        child[idx] = _clamp(child[idx] + step, lo, hi, is_int)
    return child


def load_hall_of_fame(path=DEFAULT_HOF_PATH):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return list(data.get("entries", []))


def save_hall_of_fame(entries, path=DEFAULT_HOF_PATH):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = {
        "schema_version": 2,
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "entries": list(entries),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def entry_to_configs(entry):
    """Reconstruct `(StrategyWeights, TurnSearchConfig, PowerWeights)` from HoF dict."""
    w = StrategyWeights(**entry["weights"])
    s = TurnSearchConfig(**entry["search_config"])
    p = PowerWeights(**entry["power_weights"]) if entry.get("power_weights") else DEFAULT_POWER_WEIGHTS
    return w, s, p


def build_league_pool(hof_entries, max_hof_opponents=3, include_loong=False):
    pool = list(opponent_archetypes(include_loong=include_loong))
    for entry in hof_entries[-max_hof_opponents:]:
        w, s, p = entry_to_configs(entry)
        pool.append(
            OpponentArchetype(
                f"hof_{entry['id']}",
                "royale_king",
                w,
                search_config=s,
                power_weights=p,
            )
        )
    return pool


def make_search_factory(search_cfg):
    return lambda w: TurnSearchPlanner(
        None, None, ruler_id="royale_king", weights=w, search_config=search_cfg
    )


def _eval_worker(task):
    """Top-level picklable worker for `ProcessPoolExecutor` on Windows."""
    weights, search_cfg, power_weights, seeds, opponent_pool = task
    res = evaluate_config(
        weights,
        seeds,
        quest_scores=REWARD_TIERS,
        opponent_mode="mixed",
        opponent_pool=opponent_pool,
        candidate_planner_factory=make_search_factory(search_cfg),
        scout_pool_from_round=4,
        candidate_power_weights=power_weights,
    )
    return {
        "n": res["n"],
        "seeds": res["seeds"],
        "top1": res["top1"],
        "top2": res["top2"],
        "avg_place": res["avg_place"],
        "avg_trophies": res["avg_trophies"],
        "se_trophies": res["se_trophies"],
        "trophies_list": res["trophies_list"],
    }


def _eval_batch(tasks, workers=1):
    if workers <= 1 or len(tasks) <= 1:
        return [_eval_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=min(workers, len(tasks))) as pool:
        return list(pool.map(_eval_worker, tasks))


def init_hall_of_fame(path=DEFAULT_HOF_PATH, eval_seeds=200):
    seeds = list(range(90000, 90000 + eval_seeds))
    res = _eval_worker((CHAMPION_WEIGHTS, DEFAULT_SEARCH_CONFIG, DEFAULT_POWER_WEIGHTS, seeds, None))
    entry = {
        "id": "gen0_p1_champion",
        "generation": 0,
        "weights": asdict(CHAMPION_WEIGHTS),
        "search_config": asdict(DEFAULT_SEARCH_CONFIG),
        "power_weights": asdict(DEFAULT_POWER_WEIGHTS),
        "metrics": {
            "n": res["n"],
            "top1": round(res["top1"], 2),
            "top2": round(res["top2"], 2),
            "avg_place": round(res["avg_place"], 3),
            "avg_trophies": round(res["avg_trophies"], 3),
        },
        "note": "Initial validated incumbent (CHAMPION + TurnSearch v2 + DEFAULT_POWER_WEIGHTS)",
    }
    save_hall_of_fame([entry], path=path)
    return entry


def check_promotion_gate(
    cand_holdout,
    incumbent_holdout,
    hof_worst_delta=0.0,
    min_z=2.5,
    max_hof_regression=-2.0,
):
    delta, se, z = paired_z_score(cand_holdout, incumbent_holdout)
    if z < min_z:
        return False, delta, se, z, f"z={z:+.2f} < {min_z:+.2f}"
    if hof_worst_delta < max_hof_regression:
        return False, delta, se, z, f"hof_regression={hof_worst_delta:+.2f} < {max_hof_regression:+.2f}"
    return True, delta, se, z, "PROMOTED"


def _genome_to_unit(genome):
    """Map genome vector linearly into normalized `[0, 1]^d` space for CMA-ES."""
    return np.array(
        [(float(v) - float(lo)) / max(1e-9, float(hi) - float(lo)) for v, (_, _, lo, hi, _, _) in zip(genome, GENOME_SPEC)],
        dtype=float,
    )


def _unit_to_genome(u):
    """Map normalized vector back into clamped parameter bounds."""
    out = []
    for x, (_, _, lo, hi, _, is_int) in zip(u, GENOME_SPEC):
        val = float(lo) + float(np.clip(x, 0.0, 1.0)) * (float(hi) - float(lo))
        out.append(_clamp(val, lo, hi, is_int))
    return out


class SimpleCMAES:
    """Pure-NumPy canonical CMA-ES operating in normalized `[0, 1]^d` space."""

    def __init__(self, x0, sigma=0.18, pop_size=None, seed=2026):
        self.dim = len(x0)
        self.mean = np.clip(np.asarray(x0, dtype=float), 0.0, 1.0)
        self.sigma = float(sigma)
        self.lam = int(pop_size) if pop_size is not None else (4 + int(3 * np.log(max(2, self.dim))))
        self.mu = max(1, self.lam // 2)
        raw_w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1, dtype=float))
        self.weights = raw_w / np.sum(raw_w)
        self.mu_eff = 1.0 / np.sum(self.weights ** 2)
        n = float(self.dim)
        self.cc = (4.0 + self.mu_eff / n) / (n + 4.0 + 2.0 * self.mu_eff / n)
        self.cs = (self.mu_eff + 2.0) / (n + self.mu_eff + 5.0)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mu_eff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mu_eff - 2.0 + 1.0 / self.mu_eff) / ((n + 2.0) ** 2 + self.mu_eff))
        self.damps = 1.0 + 2.0 * max(0.0, np.sqrt((self.mu_eff - 1.0) / (n + 1.0)) - 1.0) + self.cs
        self.chi_n = np.sqrt(n) * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n))
        self.pc = np.zeros(self.dim, dtype=float)
        self.ps = np.zeros(self.dim, dtype=float)
        self.C = np.eye(self.dim, dtype=float)
        self.B = np.eye(self.dim, dtype=float)
        self.D = np.ones(self.dim, dtype=float)
        self.rng = np.random.default_rng(seed)
        self._last_samples = None
        self._last_z = None

    def ask(self):
        """Sample `lam` candidate unit vectors inside `[0, 1]^d`."""
        zs = self.rng.standard_normal((self.lam, self.dim))
        ys = zs @ np.diag(self.D) @ self.B.T
        xs = np.clip(self.mean[None, :] + self.sigma * ys, 0.0, 1.0)
        self._last_z = zs
        self._last_samples = xs
        return xs

    def tell(self, fitnesses):
        """Update mean, step size, and covariance matrix (MAXIMIZING `fitnesses`)."""
        fit = np.asarray(fitnesses, dtype=float)
        order = np.argsort(-fit)[: self.mu]
        old_mean = self.mean.copy()
        sel_x = self._last_samples[order]
        self.mean = np.clip(np.sum(self.weights[:, None] * sel_x, axis=0), 0.0, 1.0)
        y_w = (self.mean - old_mean) / max(1e-9, self.sigma)
        # C^(-1/2) y_w
        inv_sqrt_y = self.B @ ((self.B.T @ y_w) / np.maximum(1e-9, self.D))
        self.ps = (1.0 - self.cs) * self.ps + np.sqrt(self.cs * (2.0 - self.cs) * self.mu_eff) * inv_sqrt_y
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = 1.0 if ps_norm / max(1e-9, np.sqrt(1.0 - (1.0 - self.cs) ** 2)) < (1.4 + 2.0 / (self.dim + 1.0)) * self.chi_n else 0.0
        self.pc = (1.0 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2.0 - self.cc) * self.mu_eff) * y_w

        art = (sel_x - old_mean[None, :]) / max(1e-9, self.sigma)
        rank_mu = (art * self.weights[:, None]).T @ art
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * rank_mu
        )
        self.C = 0.5 * (self.C + self.C.T)
        eigvals, eigvecs = np.linalg.eigh(self.C)
        eigvals = np.maximum(eigvals, 1e-10)
        self.D = np.sqrt(eigvals)
        self.B = eigvecs
        self.sigma = float(np.clip(self.sigma * np.exp((self.cs / self.damps) * (ps_norm / self.chi_n - 1.0)), 0.02, 0.45))


def run_self_play(
    generations=6,
    pop_size=8,
    eval_seeds=400,
    holdout_seeds=1500,
    min_z=2.5,
    seed=2026,
    workers=None,
    optimizer="es",
    hof_path=DEFAULT_HOF_PATH,
    include_loong=False,
):
    if optimizer not in ("es", "cma"):
        raise ValueError("optimizer must be 'es' or 'cma'")
    if workers is None:
        workers = max(1, os.cpu_count() or 1)
    rng = random.Random(seed)
    entries = load_hall_of_fame(hof_path)
    if not entries:
        print(f"[SELF-PLAY] initializing Hall of Fame at {hof_path} ...")
        entries = [init_hall_of_fame(hof_path, eval_seeds=min(200, eval_seeds))]

    incumbent_entry = entries[-1]
    inc_w, inc_s, inc_p = entry_to_configs(incumbent_entry)
    inc_genome = genome_from_configs(inc_w, inc_s, inc_p)
    best_genome = list(inc_genome)
    league_pool = build_league_pool(entries, include_loong=include_loong)
    cma = (
        SimpleCMAES(_genome_to_unit(inc_genome), sigma=0.16, pop_size=pop_size, seed=seed)
        if optimizer == "cma"
        else None
    )

    print(
        f"[SELF-PLAY] opt={optimizer} | incumbent={incumbent_entry['id']} | genes={len(GENOME_SPEC)} "
        f"| workers={workers} | league={len(league_pool)} | gen={generations} "
        f"pop={pop_size} eval={eval_seeds} holdout={holdout_seeds}"
    )

    best_eval_trophies = None
    for gen in range(1, generations + 1):
        t0 = time.monotonic()
        gen_seeds = list(range(100000 + gen * 2000, 100000 + gen * 2000 + eval_seeds))
        if cma is not None:
            xs = cma.ask()
            children = [_unit_to_genome(x) for x in xs]
            scale_info = f"sigma={cma.sigma:.2f}"
        else:
            scale = max(0.35, 1.0 - 0.12 * (gen - 1))
            children = [mutate_genome(best_genome, rng, scale=scale) for _ in range(pop_size)]
            scale_info = f"scale={scale:.2f}"

        cur_w, cur_s, cur_p = configs_from_genome(best_genome, inc_w, inc_s, inc_p)
        tasks = [(cur_w, cur_s, cur_p, gen_seeds, league_pool)]
        for ch in children:
            cw, cs, cp = configs_from_genome(ch, inc_w, inc_s, inc_p)
            tasks.append((cw, cs, cp, gen_seeds, league_pool))

        results = _eval_batch(tasks, workers=workers)
        inc_res = results[0]
        child_results = results[1:]
        if cma is not None:
            cma.tell([r["avg_trophies"] for r in child_results])

        gen_best = (inc_res["avg_trophies"], list(best_genome), inc_res)
        for ch, res in zip(children, child_results):
            if res["avg_trophies"] > gen_best[0]:
                gen_best = (res["avg_trophies"], ch, res)
        best_genome = gen_best[1]
        best_eval_trophies = gen_best[0]
        print(
            f"  [GEN {gen}/{generations}] parent={inc_res['avg_trophies']:+6.2f} "
            f"| best={gen_best[0]:+6.2f} (Top1={gen_best[2]['top1']:4.1f}% Top2={gen_best[2]['top2']:4.1f}%) "
            f"| {scale_info} | {time.monotonic() - t0:.1f}s"
        )

    diffs = format_genome_diff(inc_genome, best_genome)
    print(f"[GENOME DIFF] {len(diffs)} gene(s) changed:")
    for dline in diffs:
        print(f"    {dline}")

    if not diffs:
        print("[SELF-PLAY] no mutated genome beat incumbent on dev seeds; nothing promoted.")
        return {"promoted": False, "reason": "unchanged", "diffs": [], "entries": entries}

    # Strict held-out validation on unseen seeds (parallelized across workers!)
    t_h = time.monotonic()
    holdout = list(range(200000, 200000 + holdout_seeds))
    cand_w, cand_s, cand_p = configs_from_genome(best_genome, inc_w, inc_s, inc_p)
    inc_hold, cand_hold = _eval_batch(
        [
            (inc_w, inc_s, inc_p, holdout, league_pool),
            (cand_w, cand_s, cand_p, holdout, league_pool),
        ],
        workers=min(2, workers),
    )

    hof_worst_delta = 0.0
    if entries:
        hof_pool = build_league_pool(entries, max_hof_opponents=len(entries), include_loong=include_loong)
        if len(hof_pool) >= 3:
            hof_seeds = holdout[: min(300, len(holdout))]
            inc_hof, cand_hof = _eval_batch(
                [
                    (inc_w, inc_s, inc_p, hof_seeds, hof_pool),
                    (cand_w, cand_s, cand_p, hof_seeds, hof_pool),
                ],
                workers=min(2, workers),
            )
            hof_worst_delta = cand_hof["avg_trophies"] - inc_hof["avg_trophies"]

    promoted, delta, se, z, reason = check_promotion_gate(
        cand_hold, inc_hold, hof_worst_delta=hof_worst_delta, min_z=min_z
    )
    print(
        f"[HOLDOUT n={holdout_seeds} | {time.monotonic()-t_h:.1f}s] "
        f"inc={inc_hold['avg_trophies']:+6.2f} (Top2={inc_hold['top2']:4.1f}%) "
        f"vs cand={cand_hold['avg_trophies']:+6.2f} (Top2={cand_hold['top2']:4.1f}%) "
        f"| delta={delta:+.2f}+/-{se:.2f} (z={z:+.2f}) | hof_delta={hof_worst_delta:+.2f} -> {reason}"
    )

    if promoted:
        new_id = f"gen{len(entries)}_es_{int(time.time())}"
        new_entry = {
            "id": new_id,
            "generation": len(entries),
            "weights": asdict(cand_w),
            "search_config": asdict(cand_s),
            "power_weights": asdict(cand_p),
            "metrics": {
                "n": cand_hold["n"],
                "top1": round(cand_hold["top1"], 2),
                "top2": round(cand_hold["top2"], 2),
                "avg_place": round(cand_hold["avg_place"], 3),
                "avg_trophies": round(cand_hold["avg_trophies"], 3),
                "delta_vs_prev": round(delta, 3),
                "z_vs_prev": round(z, 3),
            },
            "diffs": diffs,
            "note": f"Promoted by self_play.py (dev_best={best_eval_trophies:+.2f})",
        }
        entries.append(new_entry)
        save_hall_of_fame(entries, path=hof_path)

    return {
        "promoted": promoted,
        "reason": reason,
        "delta": delta,
        "se": se,
        "z": z,
        "diffs": diffs,
        "entries": entries,
    }


def main():
    parser = argparse.ArgumentParser(description="P3 Evolutionary Self-Play on tournament_lab.py")
    parser.add_argument("--init-hof", action="store_true")
    parser.add_argument("--generations", type=int, default=6)
    parser.add_argument("--pop-size", type=int, default=8)
    parser.add_argument("--eval-seeds", type=int, default=400)
    parser.add_argument("--holdout-seeds", type=int, default=1500)
    parser.add_argument("--min-z", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--optimizer", choices=("es", "cma"), default="cma")
    parser.add_argument("--include-loong", action="store_true")
    parser.add_argument("--hof-path", default=DEFAULT_HOF_PATH)
    args = parser.parse_args()

    if args.init_hof:
        entry = init_hall_of_fame(path=args.hof_path, eval_seeds=args.eval_seeds)
        print(f"[HOF] initialized {args.hof_path} with {entry['id']} | {entry['metrics']}")
        return

    run_self_play(
        generations=args.generations,
        pop_size=args.pop_size,
        eval_seeds=args.eval_seeds,
        holdout_seeds=args.holdout_seeds,
        min_z=args.min_z,
        seed=args.seed,
        workers=args.workers,
        optimizer=args.optimizer,
        hof_path=args.hof_path,
        include_loong=args.include_loong,
    )


if __name__ == "__main__":
    main()
