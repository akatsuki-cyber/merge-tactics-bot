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
    raw_board = list((perceived_own or {}).get("board", ()))
    board_units = [u for u in raw_board if u.confidence >= min_conf]
    bench_units = [
        u for u in (perceived_own or {}).get("bench", ()) if u.confidence >= min_conf
    ]

    # Track 2-scan consistent crop detections (conf >= 0.60) on unmapped hexes
    # so orb-spawned troops (e.g. archer at 0.66-0.71) get grounded into
    # `state.board_map` without 1-frame noise pollution or SIFT board taps.
    pending_ground = getattr(state, "_pending_board_ground", None)
    if pending_ground is None:
        pending_ground = {}
        state._pending_board_ground = pending_ground
    seen_pending_hexes = set()

    # 1. Populate persistent board map in 0 taps (accept high-conf crop or >=0.80 yolo),
    #    strictly preserving already-confirmed `trait_dummy` hexes and guarding against
    #    overwriting an already-owned mapped troop with an unowned hallucination (e.g.
    #    YOLO mistaking `bomber` for `executioner` when `executioner` is not in `copies`).
    is_pandora_pre = getattr(state, "modifier", None) == "el_banco_de_pandora"
    known_roster = set(state.copies.keys())
    for u in board_units:
        if u.row is not None and u.col is not None:
            pos = (u.row, u.col)
            existing_name = state.board_map.get(pos)
            if existing_name == "trait_dummy":
                continue
            is_yolo = getattr(u, "source", "crop") == "yolo"
            if is_yolo:
                if u.confidence < 0.80:
                    continue
                if (
                    existing_name in known_roster
                    and not is_pandora_pre
                    and u.name not in known_roster
                ):
                    continue
            else:
                if (
                    known_roster
                    and not is_pandora_pre
                    and state.round_num >= 2
                    and u.name not in known_roster
                    and (
                        (existing_name in known_roster and u.confidence < 0.94)
                        or (existing_name is None and u.confidence < 0.85)
                    )
                ):
                    continue
            state.board_map[pos] = u.name
            pending_ground.pop(pos, None)

    allow_unowned_spawn = (
        is_pandora_pre
        or getattr(state, "modifier", None) in ("orbes_por_doquier", "youre_mine")
        or state.round_num <= 3
    )
    for u in raw_board:
        if (
            u.row is None
            or u.col is None
            or getattr(u, "source", "crop") == "yolo"
            or u.confidence < 0.60
        ):
            continue
        if known_roster and u.name not in known_roster and not is_pandora_pre:
            # Unowned troops can spawn from gold orbs / Pandora as 1*/2*, NEVER as a 3*+!
            if getattr(u, "star", 1) >= 3:
                continue
            # Outside R1-R3 or orb/Pandora modifiers, block medium-confidence unowned
            # hallucinations (e.g. R5/R6 executioner at 0.71) unless confidence >= 0.85.
            if not allow_unowned_spawn and u.confidence < 0.85:
                continue
        pos = (u.row, u.col)
        if pos in state.board_map:
            pending_ground.pop(pos, None)
            continue
        seen_pending_hexes.add(pos)
        prev_entry = pending_ground.get(pos)
        if prev_entry is not None and prev_entry[0] == u.name:
            cnt = prev_entry[1] + 1
            if cnt >= 2:
                state.board_map[pos] = u.name
                pending_ground.pop(pos, None)
                logger.info(
                    f"[GROUND] promoted 2-scan stable crop on unmapped hex{pos} -> "
                    f"{u.name} (conf={u.confidence:.2f})"
                )
            else:
                pending_ground[pos] = (u.name, cnt)
        else:
            pending_ground[pos] = (u.name, 1)

    for pos in list(pending_ground):
        if pos in state.board_map or pos not in seen_pending_hexes:
            pending_ground.pop(pos, None)

    if not board_units and not bench_units:
        return {
            "mode": "none",
            "coverage": 0.0,
            "board_named": 0,
            "bench_named": 0,
            "changes": [],
        }

    # 2. Aggregate ground-truth copies strictly from bar-anchored `UnitCropClassifier`
    #    (98.1% precision) excluding `trait_dummy` hexes so raw YOLO false positives or
    #    misclassified dummies NEVER hallucinate phantom troops!
    trusted_board = [
        u for u in board_units
        if getattr(u, "source", "crop") != "yolo"
        and state.board_map.get((u.row, u.col)) != "trait_dummy"
    ]
    trusted_bench = [u for u in bench_units if getattr(u, "source", "crop") != "yolo"]
    if not trusted_board and not trusted_bench:
        return {
            "mode": "none",
            "coverage": 0.0,
            "board_named": len(board_units),
            "bench_named": len(bench_units),
            "changes": [],
        }

    observed = {}
    min_conf_by_name = {}
    for u in trusted_board + trusted_bench:
        observed[u.name] = observed.get(u.name, 0) + star_to_copies(u.star)
        prev_c = min_conf_by_name.get(u.name)
        min_conf_by_name[u.name] = u.confidence if prev_c is None else min(prev_c, u.confidence)

    recognized = len(trusted_board) + len(trusted_bench)
    mapped_dummies = sum(1 for nm in state.board_map.values() if nm == "trait_dummy")
    dummy_bars = max(getattr(state, "num_dummies", 0), mapped_dummies)
    eff_board_expected = (
        max(len(trusted_board), total_board_detected - dummy_bars)
        if total_board_detected is not None
        else len(trusted_board)
    )
    expected_total = (
        eff_board_expected
        + (total_bench_detected if total_bench_detected is not None else len(trusted_bench))
    )
    coverage = float(recognized) / float(max(1, expected_total))

    prev_bench_slots = getattr(state, "_last_bench_slot_names", None)
    if prev_bench_slots is None:
        prev_bench_slots = {}
        state._last_bench_slot_names = prev_bench_slots

    changes = []
    min_obs_conf = min((u.confidence for u in trusted_board + trusted_bench), default=0.0)
    is_pandora = getattr(state, "modifier", None) == "el_banco_de_pandora"
    min_expected = (
        max(1, len(state.active_troops()) - 1)
        if is_pandora
        else max(2, len(state.active_troops()))
    )
    can_full_sync = (
        coverage >= full_coverage_threshold
        and expected_total > 0
        and min_obs_conf >= 0.85
        and expected_total >= min_expected
    )
    if can_full_sync:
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
        # Slot-level Pandora mutation detection: even when total coverage < 90%,
        # if `el_banco_de_pandora` transformed a previously seen bench slot from
        # `old_name` to a high-confidence `new_name != old_name` and `old_name`
        # is absent from all observed slots, decrement `old_name` safely!
        if is_pandora:
            for u in trusted_bench:
                if u.slot_idx is None or u.confidence < 0.80:
                    continue
                old_name = prev_bench_slots.get(u.slot_idx)
                if old_name and old_name != u.name and old_name not in observed:
                    old_cnt = state.copies.get(old_name, 0)
                    if old_cnt > 0:
                        dec = star_to_copies(u.star)
                        new_old = max(0, old_cnt - dec)
                        if new_old == 0:
                            state.copies.pop(old_name, None)
                            state.pending_sell.discard(old_name)
                            state.excess_sell_bench.discard(old_name)
                        else:
                            state.copies[old_name] = new_old
                        changes.append(f"pandora:{old_name}({old_cnt}->{new_old})->{u.name}")
        for name, obs_cnt in observed.items():
            prev = state.copies.get(name, 0)
            if obs_cnt > prev:
                # In partial sync, guard against single-frame misreads:
                # - Require >= 0.85 confidence on ALL detections introducing a brand-new troop
                # - Never promote `< 4` into a phantom 3* (`>= 4`) in partial mode
                #   (cap at 3 so we NEVER suppress a real 3* upgrade in the shop!)
                if prev == 0 and min_conf_by_name.get(name, 0.0) < 0.85:
                    continue
                capped_cnt = min(obs_cnt, 3) if prev < 4 else min(obs_cnt, prev + 1)
                if capped_cnt > prev:
                    state.copies[name] = capped_cnt
                    changes.append(f"+{name}({prev}->{capped_cnt})")

    # Remember confident bar-anchored bench slot identities for next round's Pandora diff
    for u in trusted_bench:
        if u.slot_idx is not None and u.confidence >= 0.80:
            prev_bench_slots[u.slot_idx] = u.name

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


# ---------------------------------------------------------------------------
# Lot 4 — Anti-Hallucination Visual Evidence & Occlusion Track Guards
# (inspired by arapchonok `dd2/vision.py` & `mt_actions.py`, adapted for 900x1600)
# ---------------------------------------------------------------------------

def reserve_deployment_needed(
    board_count: int,
    bench_count: int,
    team_cap: int,
) -> bool:
    """Return True when selling any reserve would leave us unable to fill `team_cap`.

    Multi-ruler guard: protects minimum deployable bodies across ALL rulers
    (Royale King, Barbarian King, Spirit Empress, Elixir Loong, Goblin Queen,
    Dagger Duchess) so liquidation never drops below the active board cap.
    """
    b = max(0, int(board_count))
    r = max(0, int(bench_count))
    cap = max(1, int(team_cap))
    return b < cap and (b + r) <= cap


def verify_sale_evidence(
    unit_name: str,
    star: int,
    before_elixir,
    after_elixir,
    slot_still_occupied: bool,
    elapsed_s: float = 0.0,
    min_settle_s: float = 0.45,
) -> bool:
    """Require independent visual evidence (elixir refund + slot clearance/settle) for a sale.

    Never infer a sale from optimistic shadow state alone: the elixir refund must
    reach at least `before_elixir + sell_value(unit_name, star)`, and either the
    source slot must be visually vacated or the settle window must have elapsed
    after confirmed refund (board popups can linger briefly on screen).
    """
    from config.unit_costs import sell_value

    if before_elixir is None or after_elixir is None or not unit_name:
        return False
    expected_refund = sell_value(str(unit_name), star=max(1, min(4, int(star or 1))))
    paid = int(after_elixir) >= int(before_elixir) + expected_refund
    if not paid:
        return False
    return (not slot_still_occupied) or (float(elapsed_s) >= float(min_settle_s))


def verify_item_removal_evidence(
    before_has_item: bool,
    after_has_item: bool,
    inventory_has_item_after: bool,
) -> bool:
    """Confirm an equipment item was removed only when it vanished from bearer AND returned to tray."""
    return bool(before_has_item and (not after_has_item) and inventory_has_item_after)


class OcclusionTrackGuard:
    """Short-window (<= 0.6s) temporal guard against transient visual occlusions.

    Prevents a spell VFX, gold orb, or deploy banner from turning a confirmed
    board unit into a hallucinated empty hex or overwriting its identity on a
    single noisy frame.
    """

    def __init__(self, window_s: float = 0.60):
        self.window_s = float(window_s)
        self._tracks = {}  # (row, col) -> (name, star, ts)
        self.obscured = set()

    def reset(self):
        self._tracks.clear()
        self.obscured.clear()

    def invalidate_hex(self, pos):
        self._tracks.pop(pos, None)
        self.obscured.discard(pos)

    def update(self, observed_units: dict, now_ts: float) -> dict:
        """Merge `observed_units: {(r, c): (name, star)}` with occlusion memory.

        - Confirmed `(name, star)` detections refresh the track timestamp.
        - Missing hexes still within `window_s` are flagged in `self.obscured`
          and NOT immediately declared vacant.
        - Stale tracks older than `window_s` expire naturally.
        """
        self.obscured.clear()
        next_tracks = {}
        merged = dict(observed_units)

        for pos, val in observed_units.items():
            if val is not None and val[0]:
                next_tracks[pos] = (val[0], int(val[1] or 1), float(now_ts))

        for pos, (nm, st, ts) in self._tracks.items():
            if pos in next_tracks:
                continue
            age = float(now_ts) - ts
            if 0.0 <= age <= self.window_s:
                self.obscured.add(pos)
                next_tracks[pos] = (nm, st, ts)
                merged[pos] = (nm, st)

        self._tracks = next_tracks
        return merged
