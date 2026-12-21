"""
Ground-truth state reconciliation between zero-tap ONNX perception and `RunState`.

Eliminates `state.copies` and `state.board_map` drift caused by missed taps,
El banco de Pandora transformations, Orbes por doquier troop spawns, quest
rewards, or shop refresh glitches.
"""

import logging

logger = logging.getLogger(__name__)


def star_to_copies(star: int) -> int:
    """Exact copy count implied by a unit's star tier (1->1, 2->2, 3->4, 4->8)."""
    if star >= 4:
        return 8
    if star == 3:
        return 4
    if star == 2:
        return 2
    return 1


def reconcile_state_with_perception(
    state,
    perceived_own,
    total_board_detected=None,
    total_bench_detected=None,
    min_conf=0.72,
    full_coverage_threshold=0.90,
):
    """Reconcile `state.board_map` and `state.copies` against live zero-tap perception.

    Behavior:
    - Always populates `state.board_map[(row, col)] = name` for every high-confidence
      perceived board unit (0 taps!).
    - Computes exact copy totals across board + bench (`1*->1, 2*->2, 3*->4, 4*->8`).
    - When `coverage >= full_coverage_threshold` (virtually every occupied slot
      was confidently classified), performs FULL reconciliation: corrects both
      under-counts (Pandora / Orb spawns / starter) and over-counts (phantom buys /
      Pandora mutations).
    - When `coverage < full_coverage_threshold`, performs SAFE upward-only
      reconciliation so untracked troops are discovered without deleting an
      unrecognized unit.
    """
    board_units = [
        u for u in (perceived_own or {}).get("board", ()) if u.confidence >= min_conf
    ]
    bench_units = [
        u for u in (perceived_own or {}).get("bench", ()) if u.confidence >= min_conf
    ]
    if not board_units and not bench_units:
        return {
            "mode": "none",
            "coverage": 0.0,
            "board_named": 0,
            "bench_named": 0,
            "changes": [],
        }

    # 1. Populate persistent board map in 0 taps
    for u in board_units:
        if u.row is not None and u.col is not None:
            state.board_map[(u.row, u.col)] = u.name

    # 2. Aggregate exact ground-truth copies across board + bench
    observed = {}
    for u in board_units + bench_units:
        observed[u.name] = observed.get(u.name, 0) + star_to_copies(u.star)

    recognized = len(board_units) + len(bench_units)
    expected_total = (
        (total_board_detected if total_board_detected is not None else len(board_units))
        + (total_bench_detected if total_bench_detected is not None else len(bench_units))
    )
    coverage = float(recognized) / float(max(1, expected_total))

    changes = []
    if coverage >= full_coverage_threshold and expected_total > 0:
        mode = "full"
        # Drop phantom / Pandora-mutated troops no longer physically present
        for name in list(state.copies):
            if name not in observed:
                old = state.copies.pop(name)
                state.pending_sell.discard(name)
                state.excess_sell_bench.discard(name)
                changes.append(f"-{name}({old}->0)")
        for name, obs_cnt in observed.items():
            prev = state.copies.get(name, 0)
            if prev != obs_cnt:
                state.copies[name] = obs_cnt
                changes.append(f"{name}({prev}->{obs_cnt})")
    else:
        mode = "partial"
        for name, obs_cnt in observed.items():
            prev = state.copies.get(name, 0)
            if obs_cnt > prev:
                state.copies[name] = obs_cnt
                changes.append(f"+{name}({prev}->{obs_cnt})")

    if changes:
        logger.info(
            f"[GROUND] {mode} sync (cov={coverage*100:.0f}%, "
            f"board={len(board_units)}, bench={len(bench_units)}): {', '.join(changes)}"
        )

    return {
        "mode": mode,
        "coverage": coverage,
        "board_named": len(board_units),
        "bench_named": len(bench_units),
        "changes": changes,
    }
