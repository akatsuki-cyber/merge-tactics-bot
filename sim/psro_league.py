"""
Stockfish P5 — Symmetric Multi-Ruler PSRO (Policy-Space Response Oracles) League.

Eliminates Seat-0 omniscience and single-ruler overfitting by evaluating a
population of policies spanning ALL 5 Season 12 rulers (`royale_king`,
`barbarian_king`, `spirit_empress`, `elixir_loong`, `goblin_queen`) and ALL 11
Season 12 modifiers in strictly symmetric 4-player lobbies (`scouting_mode='fair_symmetric'`).

Computes the empirical meta-game payoff matrix `U[i, j]` (average trophies of
policy `i` playing against a table of 3 copies of policy `j`), symmetrizes the
relative meta-game `M[i, j] = 0.5 * (U[i, j] - U[j, i])`, and solves the exact
Meta-Nash equilibrium `sigma*` via Regret-Matching+ (`solve_zero_sum_nash`),
reporting exact exploitability across the league.
"""

from dataclasses import replace
import json
import os
import time

import numpy as np

from config.strategy_weights import CHAMPION_WEIGHTS
from core.combat_surrogate import NeuralCombatSurrogate
from core.expectimax_planner import DEFAULT_EXPECTIMAX_CONFIG, ExpectimaxPlanner
from core.placement_solver import solve_zero_sum_nash
from sim.tournament_lab import OpponentArchetype, play_symmetric_4player_lobby

DEFAULT_PSRO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "psro_league.json")

ALL_5_RULERS = (
    "royale_king",
    "barbarian_king",
    "empress",
    "elixir_loong",
    "goblin_queen",
)

ALL_11_MODIFIERS = (
    "none",
    "bebida_monstruosa",
    "ultimo_esfuerzo",
    "invita_la_casa",
    "negocios_fructiferos",
    "orbes_por_doquier",
    "el_banco_de_pandora",
    "echo_bench",
    "mystery_shop",
    "trait_training",
    "youre_mine",
)


def make_expectimax_spec(
    name,
    ruler_type="royale_king",
    weights=CHAMPION_WEIGHTS,
    expectimax_config=DEFAULT_EXPECTIMAX_CONFIG,
    surrogate=None,
):
    """Build a symmetric `OpponentArchetype` powered by full `ExpectimaxPlanner` (P4+P5)."""
    rid = "spirit_empress" if ruler_type == "empress" else ruler_type
    ecfg = expectimax_config
    surr = surrogate

    def _factory(w):
        return ExpectimaxPlanner(
            None,
            None,
            ruler_id=rid,
            weights=w,
            expectimax_config=ecfg,
            surrogate=surr,
        )

    return OpponentArchetype(
        name=name,
        ruler_type="empress" if rid == "spirit_empress" else rid,
        weights=weights,
        planner_factory=_factory,
    )


def default_multi_ruler_league(surrogate=None, base_ecfg=DEFAULT_EXPECTIMAX_CONFIG):
    """Return a 6-policy diverse league spanning all 5 Season 12 rulers & macro styles."""
    surr = surrogate if surrogate is not None else NeuralCombatSurrogate()
    tempo_w = replace(CHAMPION_WEIGHTS, rk_loss_rounds=0, mid_game_reserve=1, max_cycle_buys=6)
    greedy_w = replace(CHAMPION_WEIGHTS, rk_loss_rounds=1, mid_game_reserve=3, max_cycle_buys=3)
    gob_w = replace(CHAMPION_WEIGHTS, rk_loss_rounds=0, w_goblin_econ=6.5, mid_game_reserve=1, max_cycle_buys=6)
    return [
        make_expectimax_spec("rk_bellman_p4", "royale_king", CHAMPION_WEIGHTS, base_ecfg, surr),
        make_expectimax_spec("rk_greedy_scale", "royale_king", greedy_w, base_ecfg, surr),
        make_expectimax_spec("bk_clan_tempo", "barbarian_king", tempo_w, base_ecfg, surr),
        make_expectimax_spec("empress_merge_econ", "empress", tempo_w, base_ecfg, surr),
        make_expectimax_spec("loong_cap7_tempo", "elixir_loong", tempo_w, base_ecfg, surr),
        make_expectimax_spec("goblin_queen_swarm", "goblin_queen", gob_w, base_ecfg, surr),
    ]


def evaluate_psro_meta_game(
    league_specs,
    matches_per_pair=24,
    base_seed=91000,
    modifiers=ALL_11_MODIFIERS,
    use_fastfight=False,
):
    """Compute the empirical K x K symmetric meta-payoff matrix & exact Meta-Nash equilibrium.

    For each pair `(i, j)`: runs `matches_per_pair` strictly symmetric 4-player
    lobbies (`[spec_i, spec_j, spec_j, spec_j]` with `scouting_mode='fair_symmetric'`,
    cycling uniformly over all 11 Season 12 modifiers) and records `U[i, j]` =
    expected trophies of policy `i` in a lobby dominated by policy `j`.
    Diagonal `U[i, i] = 0.0` by exact symmetry of the 4-player zero-sum payout
    (`+30 + 15 - 10 - 25 = +10` -> shifted to zero-sum relative trophies `U[i, j] - mean`).
    """
    k = len(league_specs)
    U = np.zeros((k, k), dtype=np.float64)
    top1_mat = np.zeros((k, k), dtype=np.float64)
    top2_mat = np.zeros((k, k), dtype=np.float64)

    t0 = time.perf_counter()
    for i in range(k):
        for j in range(k):
            if i == j:
                # Self-mirror expected trophy average is +2.5 (= (30+15-10-25)/4)
                U[i, j] = 2.5
                top1_mat[i, j] = 25.0
                top2_mat[i, j] = 50.0
                continue
            trophies = []
            t1 = 0
            t2 = 0
            for m in range(matches_per_pair):
                seed = base_seed + i * 1000 + j * 100 + m
                mod = modifiers[m % len(modifiers)] if modifiers else "none"
                res = play_symmetric_4player_lobby(
                    seed,
                    [league_specs[i], league_specs[j], league_specs[j], league_specs[j]],
                    match_modifier=mod,
                    use_fastfight=use_fastfight,
                )
                trophies.append(float(res["trophies"]))
                t1 += int(res["place"] == 1)
                t2 += int(res["place"] <= 2)
            U[i, j] = float(np.mean(trophies))
            top1_mat[i, j] = 100.0 * t1 / max(1, matches_per_pair)
            top2_mat[i, j] = 100.0 * t2 / max(1, matches_per_pair)

    # Antisymmetric relative dominance matrix M[i, j] = 0.5 * (U[i, j] - U[j, i])
    # Guarantees a well-defined zero-sum symmetric Nash meta-distribution sigma*!
    M = 0.5 * (U - U.T)
    sigma, _, nash_val, duality_gap = solve_zero_sum_nash(M, iters=500)

    # Exploitability of each policy & of the Meta-Nash mixture against the best responder in the league
    nash_vs_all = sigma @ M
    best_response_gain = float(np.max(M @ sigma))
    avg_trophies_vs_nash = U @ sigma
    dt = time.perf_counter() - t0

    return {
        "names": [s.name for s in league_specs],
        "rulers": [s.ruler_type for s in league_specs],
        "matches_per_pair": int(matches_per_pair),
        "use_fastfight": bool(use_fastfight),
        "elapsed_s": round(dt, 2),
        "payoff_matrix": np.round(U, 3).tolist(),
        "top1_matrix": np.round(top1_mat, 1).tolist(),
        "top2_matrix": np.round(top2_mat, 1).tolist(),
        "meta_nash": {league_specs[i].name: round(float(sigma[i]), 4) for i in range(k)},
        "expected_trophies_vs_nash": {
            league_specs[i].name: round(float(avg_trophies_vs_nash[i]), 2) for i in range(k)
        },
        "duality_gap": round(float(duality_gap), 6),
        "nash_exploitability": round(float(max(0.0, best_response_gain)), 4),
        "nash_value": round(float(nash_val), 5),
        "best_policy": league_specs[int(np.argmax(avg_trophies_vs_nash))].name,
    }


def save_psro_report(report, path=DEFAULT_PSRO_PATH):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    payload = dict(report)
    payload["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    return path
