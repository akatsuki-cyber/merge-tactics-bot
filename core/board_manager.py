"""
Bench-to-board deployment, upgrading swaps, persistent board map, and
full frontline/mid/backline positioning.

Runs in a strict time budget (~5.5s max) at the end of a deploy pass:
1. Prunes stale entries in `state.board_map` against live detected hexes so we
   remember every previously identified unit across rounds with zero re-taps.
2. Open-slot deployment: deploys strongest bench units directly onto the best
   unoccupied hex for their role (`front` row 0, `mid` row 1, `back` row 3).
3. Instant zero-tap star swaps: if any 2*/3* sits on the bench while a lower-star
   unit fights on the arena, swaps them in one drag (~300ms, zero SIFT).
4. Smart same-star value/synergy swap: uses `state.board_map` first (0 taps!)
   and inspects up to 3 lowest-star board units to replace weak 1* units with
   strong bench carries/synergies, queueing swapped-out junk for selling.
5. Full-board frontline/mid/backline positioning audit: swaps mispositioned
   ranged carries off row 0/1 with backline tanks in 1 drag, tucks exposed
   ranged units into row 3 corners, and pushes backline tanks onto row 0.
"""

from dataclasses import replace
import logging
import time

from config.board_layout import BENCH_CELLS, PANEL_CLOSE_TAP, PLAYER_HEX_ROWS
from config.traits import TROOP_TRAITS
from config.unit_roles import PREFERRED_HEXES, combat_power, troop_role
from core.placement_solver import solve_placement_sim
from core.state_grounding import reconcile_state_with_perception
from core.ui_wait import is_fast_transport, wait_for_frame

logger = logging.getLogger(__name__)

DRAG_DURATION_MS = 520
BENCH_GRAB_DY = -25  # grab troop torso center on wooden bench (above plank bottom)
MIN_BENCH_UPGRADE_POWER = 28.0
MIN_SWAP_POWER_GAIN = 8.0
MAX_REPOSITIONS_PER_ROUND = 2


def _star_to_copies(star):
    """Exact copy count represented by a troop's star level (1->1, 2->2, 3->4, 4->8)."""
    if star >= 4:
        return 8
    if star == 3:
        return 4
    if star == 2:
        return 2
    return 1


class BoardManager:
    def __init__(self, reader, adb, dataset_collector=None, surrogate=None):
        self.reader = reader
        self.adb = adb
        self.dataset_collector = dataset_collector
        self.surrogate = surrogate

    @staticmethod
    def _preferred_hex_order(role, scout_intel=None, is_assassin=False):
        """Return counter-positioned (row, col) preference list using `scout_intel`.

        - Frontline tanks match the enemy's heavy side (absorb strongest carry).
        - Ranged carries dodge to the OPPOSITE backline corner from enemy's heavy side.
        - Assassins align on the SAME side as enemy's backline cluster.
        """
        heavy = (scout_intel or {}).get("heavy_side")
        back_side = (scout_intel or {}).get("backline_side")

        if is_assassin and back_side in ("left", "right"):
            cols = (0, 1, 2, 3, 4) if back_side == "left" else (4, 3, 2, 1, 0)
            return [(1, c) for c in cols] + [(0, c) for c in cols] + [(2, c) for c in cols]

        if role == "back" and heavy in ("left", "right"):
            # Dodge enemy's heavy side by tucking into the opposite backline corner!
            cols = (4, 3, 2, 1, 0) if heavy == "left" else (0, 1, 2, 3, 4)
            return [(3, c) for c in cols] + [(2, c) for c in cols] + [(1, c) for c in cols]

        if role == "front" and heavy in ("left", "right"):
            # Mirror enemy's heavy side with our primary frontline tanks!
            cols = (1, 0, 2, 3, 4) if heavy == "left" else (3, 4, 2, 1, 0)
            return [(0, c) for c in cols] + [(1, c) for c in cols] + [(2, c) for c in cols]

        return PREFERRED_HEXES.get(role, PREFERRED_HEXES["front"])

    @classmethod
    def _best_empty_hex(cls, role, occupied_hexes, scout_intel=None, is_assassin=False):
        """Return (row, col, x, y) of the best unoccupied hex for `role`, or None."""
        for r, c in cls._preferred_hex_order(role, scout_intel=scout_intel, is_assassin=is_assassin):
            if (r, c) not in occupied_hexes:
                hx, hy = PLAYER_HEX_ROWS[r][c]
                return r, c, hx, hy
        for r, row_cells in enumerate(PLAYER_HEX_ROWS):
            for c, (hx, hy) in enumerate(row_cells):
                if (r, c) not in occupied_hexes:
                    return r, c, hx, hy
        return None

    def scout_next_opponent(
        self,
        screen,
        state,
        pool_tracker=None,
        max_identifies=2,
        identify_budget=1.2,
    ):
        """Quickly tap the glowing pink next-opponent portrait (R4+) to read layout & key troops.

        Skips dead/eliminated opponents, keeps R5/R6 scouting ultra-fast (layout-only
        peek when deploy timer < 72% so we never steal 7-10s of late-round rolling
        time clicking enemy cards), and always returns immediately to our own board.
        """
        if screen is None or state.round_num < 4 or state.scouted_round == state.round_num:
            return None
        t_ratio = self.reader.deploy_time_ratio(screen)
        if t_ratio is not None and t_ratio < 0.55:
            return None

        matchup = self.reader.top_bar_matchup(screen)
        if not matchup:
            return None
        if pool_tracker is not None:
            for d_slot in matchup.get("dead_slots") or ():
                pool_tracker.eliminate_opponent(f"slot_{d_slot}")

        # On late high-elixir rounds (R5/R6) avoid clicking enemy portraits unless
        # plenty of timer remains — layout peek alone takes ~0.8s instead of 7-10s!
        effective_max_id = max_identifies
        if state.round_num >= 5 and (t_ratio is not None and t_ratio < 0.78):
            effective_max_id = 0
        elif state.round_num >= 5:
            effective_max_id = min(effective_max_id, 1)

        our_units = self.reader.board_units(screen)
        our_power = sum(u.star * u.star for u in our_units)

        t_opp = time.monotonic()
        self.adb.tap(*matchup["opp_center"])
        opp_shot, enemies_res = wait_for_frame(
            self.adb,
            lambda f: self.reader.enemy_units_detected(f) or None,
            timeout_s=0.80,
            poll_s=0.05,
            min_wait_s=0.16,
            after_ts=t_opp,
            fallback_sleep_s=0.38,
        )
        enemies = enemies_res or []

        # Live Blackjack scouting: prefer zero-tap ONNX perception (names ALL
        # enemy units in < 10 ms with 0 clicks!), falling back to SIFT tapping.
        enemy_units_named = []
        opp_copies = {}
        perception = getattr(self.reader, "perception", None)
        if enemies and perception is not None and perception.enabled:
            perceived_enemies = perception.perceive_enemy(opp_shot, self.reader)
            for pu in perceived_enemies:
                copies = _star_to_copies(pu.star)
                enemy_units_named.append({
                    "name": pu.name,
                    "row": pu.row,
                    "col": pu.col,
                    "star": pu.star,
                    "copies": copies,
                    "conf": round(pu.confidence, 3),
                })
                opp_copies[pu.name] = opp_copies.get(pu.name, 0) + copies

        if (
            not enemy_units_named
            and enemies
            and effective_max_id > 0
            and (t_ratio is None or t_ratio >= 0.60)
        ):
            id_deadline = time.time() + identify_budget
            priority_enemies = sorted(
                enemies,
                key=lambda u: (-u.star, u.row if u.row is not None else 0),
            )
            for eu in priority_enemies[:effective_max_id]:
                if time.time() >= id_deadline:
                    break
                name = self._identify_cell(eu.x, eu.y)
                if not name:
                    continue
                if self.dataset_collector is not None and opp_shot is not None:
                    self.dataset_collector.record_unit(
                        opp_shot,
                        name,
                        eu.x,
                        eu.y,
                        zone="enemy",
                        match_id=state.match_id,
                        round_num=state.round_num,
                        pos_key=(eu.row, eu.col),
                        frame_key=f"{state.match_id}_R{state.round_num}_enemy_slot{matchup['opp_slot']}",
                    )
                copies = _star_to_copies(eu.star)
                enemy_units_named.append({
                    "name": name,
                    "row": eu.row,
                    "col": eu.col,
                    "star": eu.star,
                    "copies": copies,
                })
                opp_copies[name] = opp_copies.get(name, 0) + copies

        # Always return immediately to our own board!
        t_back = time.monotonic()
        self.adb.tap(*matchup["self_center"])
        back_shot, _ = wait_for_frame(
            self.adb,
            lambda f: bool(self.reader.board_units(f)) if our_units else (f is not None),
            timeout_s=0.75,
            poll_s=0.05,
            min_wait_s=0.12,
            after_ts=t_back,
            fallback_sleep_s=0.30,
        )
        if back_shot is not None and not self.reader.board_units(back_shot) and our_units:
            t_back2 = time.monotonic()
            self.adb.tap(*matchup["self_center"])
            wait_for_frame(
                self.adb,
                lambda f: bool(self.reader.board_units(f)),
                timeout_s=0.60,
                poll_s=0.05,
                min_wait_s=0.10,
                after_ts=t_back2,
                fallback_sleep_s=0.25,
            )

        state.scouted_round = state.round_num
        if not enemies:
            return None

        left_p = sum(u.star * u.star for u in enemies if u.col <= 1)
        center_p = sum(u.star * u.star for u in enemies if u.col == 2)
        right_p = sum(u.star * u.star for u in enemies if u.col >= 3)
        enemy_power = left_p + center_p + right_p

        if left_p > right_p + 1:
            heavy_side = "left"
        elif right_p > left_p + 1:
            heavy_side = "right"
        else:
            heavy_side = "center"

        back_enemies = [u for u in enemies if u.row >= 1] or enemies
        b_left = sum(u.star * u.star for u in back_enemies if u.col <= 1)
        b_right = sum(u.star * u.star for u in back_enemies if u.col >= 3)
        if b_left > b_right:
            backline_side = "left"
        elif b_right > b_left:
            backline_side = "right"
        else:
            backline_side = heavy_side

        threat_high = (state.round_num >= 4 and enemy_power >= our_power + 4)
        intel = {
            "opp_slot": matchup["opp_slot"],
            "enemy_count": len(enemies),
            "enemy_power": enemy_power,
            "our_power": our_power,
            "heavy_side": heavy_side,
            "backline_side": backline_side,
            "left_power": left_p,
            "right_power": right_p,
            "enemy_units": enemy_units_named,
            "enemy_copies": opp_copies,
        }
        state.scout_intel = intel
        state.scout_threat_high = threat_high
        if pool_tracker is not None and opp_copies:
            pool_tracker.update_opponent(
                f"slot_{matchup['opp_slot']}", opp_copies, round_num=state.round_num
            )
        named_str = ", ".join(f"{e['name']}({e['star']}*)" for e in enemy_units_named) or "none"
        logger.info(
            f"[SCOUT] R{state.round_num} next opp (slot {matchup['opp_slot']}): "
            f"{len(enemies)} units (power={enemy_power} vs ours={our_power}) | "
            f"heavy={heavy_side}, back={backline_side} | named=[{named_str}] | "
            f"threat={'HIGH (All-In!)' if threat_high else 'normal'}"
        )
        return intel

    def _identify_cell(self, x, y):
        """Tap a unit cell, read its troop portrait via SIFT, and close the panel."""
        t_tap = time.monotonic()
        self.adb.tap(x, y)
        _, name = wait_for_frame(
            self.adb,
            lambda f: self.reader.identify_unit(f),
            timeout_s=0.65,
            poll_s=0.07,
            min_wait_s=0.10,
            after_ts=t_tap,
            fallback_sleep_s=0.22,
        )
        if name is not None:
            self.adb.tap(*PANEL_CLOSE_TAP)
            if is_fast_transport(self.adb):
                wait_for_frame(
                    self.adb,
                    lambda f: f is None or self.reader.identify_unit(f) is None,
                    timeout_s=0.35,
                    poll_s=0.06,
                    min_wait_s=0.06,
                )
            else:
                time.sleep(0.12)
        return name

    def _drag(self, x1, y1, x2, y2, duration_ms=DRAG_DURATION_MS):
        # Binary scrcpy control drags include built-in grab/drop pauses at 60Hz,
        # so they can run crisply (~340ms) without needing the 520ms shell padding.
        eff_ms = (
            min(duration_ms, 360)
            if getattr(self.adb, "control_active", False)
            else duration_ms
        )
        self.adb.swipe(x1, y1, x2, y2, duration_ms=eff_ms)
        if not is_fast_transport(self.adb):
            time.sleep(0.35)
        else:
            time.sleep(0.10)

    @staticmethod
    def _duplicate_board_hexes(board_units, board_map):
        """Return `{pos: primary_star}` for any board hex whose troop name already
        appears on another board hex with >= star level.

        In Merge Tactics, duplicate troops on the board contribute ZERO extra
        trait synergies and should be swapped out for distinct synergy units
        (sending a 1* waiting-for-3* copy safely to bench, or selling a 1*/2*
        excess duplicate of an already-3* troop).
        """
        by_name = {}
        unit_star = {(u.row, u.col): u.star for u in board_units if u.row is not None}
        for pos, name in board_map.items():
            if pos not in unit_star:
                continue
            by_name.setdefault(name, []).append((unit_star[pos], pos))
        dups = {}
        for name, entries in by_name.items():
            if len(entries) < 2:
                continue
            entries.sort(key=lambda x: (-x[0], x[1]))
            primary_star = entries[0][0]
            for _, pos in entries[1:]:
                dups[pos] = primary_star
        return dups

    @staticmethod
    def _prune_board_map(state, occupied_hexes):
        """Drop remembered hex entries that are no longer occupied on screen."""
        for pos in list(state.board_map):
            if pos not in occupied_hexes:
                del state.board_map[pos]

    def _occupied_hexes(self, screen, board_units):
        """Union of health-bar-detected hexes and visually non-empty grass hexes.

        Checking arena grass (<82% green = occupied) makes it physically
        impossible to mistake a troop whose health bar was momentarily hidden
        by a merge/+1 animation (e.g. a 3* Dark Prince!) for an empty hex.
        """
        occ = {(u.row, u.col) for u in board_units if u.row is not None}
        if screen is not None:
            for r in range(len(PLAYER_HEX_ROWS)):
                for c in range(len(PLAYER_HEX_ROWS[r])):
                    if not self.reader.is_hex_empty(screen, r, c):
                        occ.add((r, c))
        return occ

    def optimize(self, screen, state, allow_deploy=True, budget=5.5):
        """Optimize board vs bench lineup and positioning within `budget` seconds."""
        actions = {"star_swaps": 0, "deploys": 0, "value_swaps": 0, "repositions": 0}
        if screen is None or not allow_deploy:
            return actions
        if self.reader.phase(screen) != "deploy":
            return actions

        deadline = time.time() + budget
        board_units = self.reader.board_units(screen)
        bench_units = self.reader.bench_units_detected(screen)
        logger.info(
            f"[BOARD] scan: {len(board_units)} board "
            f"{[(u.row, u.col, f'{u.star}*') for u in board_units]} | "
            f"{len(bench_units)} bench {[(u.slot_idx, f'{u.star}*') for u in bench_units]}"
        )

        # Safety guard: if 0 board units detected on R2+, battle transition started
        if not board_units and state.round_num >= 2:
            return actions
        if not board_units and not bench_units:
            state.board_map.clear()
            return actions

        occupied_hexes = self._occupied_hexes(screen, board_units)
        self._prune_board_map(state, occupied_hexes)
        used_bench_slots = set()
        used_board_hexes = set()

        # Zero-tap ONNX grounding: identify ALL board + bench troops in < 10 ms
        # with 0 clicks, reconciling `state.board_map` and `state.copies`!
        bench_name_cache = {}
        perception = getattr(self.reader, "perception", None)
        if perception is not None and perception.enabled:
            perceived_own = perception.perceive_own(screen, self.reader)
            reconcile_state_with_perception(
                state,
                perceived_own,
                total_board_detected=len(board_units),
                total_bench_detected=len(bench_units),
            )
            for pu in perceived_own.get("bench", ()):
                if pu.slot_idx is not None and pu.confidence >= 0.72:
                    bench_name_cache[pu.slot_idx] = pu.name

        # --- Step 1: Deploy strongest bench units into TRULY open board slots FIRST ---
        # Compare team_cap against BOTH detected bars and visually occupied grass
        # hexes so we NEVER drag a 1* bench unit onto an already-occupied 2*/3* hex!
        team_cap = min(6, state.round_num + 1) + (1 if state.has_extra_team_size else 0)
        true_board_count = max(len(board_units), len(occupied_hexes))
        open_slots = max(0, team_cap - true_board_count)
        if open_slots > 0 and bench_units and time.time() < deadline:
            active = state.active_troops()
            carries = state.carry_troops()
            board_names_known = set(state.board_map.values())
            deploy_candidates = []
            for bu in sorted(bench_units, key=lambda u: -u.star):
                if time.time() >= deadline - 0.6:
                    break
                name = bench_name_cache.get(bu.slot_idx)
                if name is None:
                    name = self._identify_cell(bu.x, bu.y)
                    if name is not None and self.dataset_collector is not None:
                        self.dataset_collector.record_unit(
                            screen,
                            name,
                            bu.x,
                            bu.y,
                            zone="bench",
                            match_id=state.match_id,
                            round_num=state.round_num,
                            pos_key=("bench", bu.slot_idx),
                            frame_key=f"{state.match_id}_R{state.round_num}_own",
                        )
                if name is None:
                    if bu.star < 2:
                        continue
                    eff_star = bu.star
                    pwr = 45.0 * eff_star
                    role = "front"
                    label = f"unknown_{eff_star}*"
                elif name in state.pending_sell:
                    continue
                else:
                    # If we hold a 2*+ of `name` and it's not already on board,
                    # trust `state.star(name)` even if the silver badge was occluded!
                    st_known = state.star(name)
                    eff_star = max(bu.star, st_known) if name not in board_names_known else bu.star
                    pwr = combat_power(name, eff_star, active, carries)
                    role = troop_role(name)
                    label = name
                deploy_candidates.append((pwr, eff_star, bu, name, role, label))

            deploy_candidates.sort(key=lambda x: -x[0])
            for _, eff_star, bu, name, role, label in deploy_candidates:
                if open_slots <= 0 or time.time() >= deadline:
                    break
                dest = self._best_empty_hex(
                    role,
                    occupied_hexes,
                    scout_intel=state.scout_intel,
                    is_assassin=(name is not None and "assassin" in TROOP_TRAITS.get(name, ())),
                )
                if dest is None:
                    break
                r, c, hx, hy = dest
                logger.info(
                    f"[BOARD] deploying {label} ({eff_star}*, {role}) from "
                    f"bench[{bu.slot_idx}] -> hex({r},{c})"
                )
                self._drag(bu.x, bu.y + BENCH_GRAB_DY, hx, hy)
                occupied_hexes.add((r, c))
                if name is not None:
                    state.board_map[(r, c)] = name
                    board_names_known.add(name)
                used_bench_slots.add(bu.slot_idx)
                actions["deploys"] += 1
                open_slots -= 1

            if actions["deploys"] > 0 and time.time() < deadline:
                screen = self.adb.screenshot()
                if self.reader.phase(screen) != "deploy":
                    return actions
                board_units = self.reader.board_units(screen)
                bench_units = self.reader.bench_units_detected(screen)
                occupied_hexes = self._occupied_hexes(screen, board_units)
                self._prune_board_map(state, occupied_hexes)

        # --- Step 2: Role-aware higher-star bench -> board swaps ---
        # Identify each 2*+ bench carry when budget allows so tanks (e.g. Knight)
        # swap onto frontline hexes (row 0-1) instead of being dumped at row 3!
        bench_by_star = sorted(bench_units, key=lambda u: -u.star)
        dup_hexes = self._duplicate_board_hexes(board_units, state.board_map)
        board_max_star_by_name = {}
        for fu in board_units:
            nm = state.board_map.get((fu.row, fu.col))
            if nm:
                board_max_star_by_name[nm] = max(board_max_star_by_name.get(nm, 0), fu.star)

        for bu in bench_by_star:
            if time.time() >= deadline:
                break
            if bu.slot_idx in used_bench_slots or bu.star < 2:
                continue
            bx, by = (
                BENCH_CELLS[bu.slot_idx]
                if 0 <= bu.slot_idx < len(BENCH_CELLS)
                else (bu.x, bu.y)
            )
            bu_name = bench_name_cache.get(bu.slot_idx)
            bu_role = troop_role(bu_name) if bu_name else None
            if bu_name is None and time.time() < deadline - 1.2:
                bu_name = self._identify_cell(bx, by)
                if bu_name is not None and self.dataset_collector is not None:
                    self.dataset_collector.record_unit(
                        screen,
                        bu_name,
                        bx,
                        by,
                        zone="bench",
                        match_id=state.match_id,
                        round_num=state.round_num,
                        pos_key=("bench", bu.slot_idx),
                        frame_key=f"{state.match_id}_R{state.round_num}_own",
                    )
            if bu_name:
                bu_role = troop_role(bu_name)
                # Do NOT put a 2* duplicate onto the board when a 3* (or >= star)
                # copy of the exact same troop is already fighting!
                if board_max_star_by_name.get(bu_name, 0) >= bu.star:
                    if board_max_star_by_name.get(bu_name, 0) >= 3 or state.copies.get(bu_name, 0) >= 4:
                        state.excess_sell_bench.add(bu_name)
                    used_bench_slots.add(bu.slot_idx)
                    continue

            if bu_role == "front":
                ordered_board = sorted(
                    board_units,
                    key=lambda u: (0 if (u.row, u.col) in dup_hexes else 1, u.star, u.row if u.row is not None else 2),
                )
            elif bu_role == "back":
                ordered_board = sorted(
                    board_units,
                    key=lambda u: (0 if (u.row, u.col) in dup_hexes else 1, u.star, -(u.row if u.row is not None else 1)),
                )
            else:
                # Unknown role: prefer duplicate hexes first, then middle rows
                ordered_board = sorted(
                    board_units,
                    key=lambda u: (0 if (u.row, u.col) in dup_hexes else 1, u.star, abs((u.row if u.row is not None else 1) - 1)),
                )

            candidates = []
            for fu in ordered_board:
                if (fu.row, fu.col) in used_board_hexes:
                    continue
                known_f = state.board_map.get((fu.row, fu.col))
                is_dup = (fu.row, fu.col) in dup_hexes
                # Never inflate a 1*/2* duplicate's star to the primary 3*'s star!
                eff_f_star = fu.star if is_dup else (max(fu.star, state.star(known_f)) if known_f else fu.star)
                if eff_f_star < bu.star and eff_f_star < 3:
                    candidates.append(fu)
            if not candidates:
                break

            label_b = f"{bu_name} ({bu.star}*, {bu_role})" if bu_name else f"{bu.star}*"
            swapped_any = False
            # Try up to 2 lower-star board targets if the first hex (e.g. row 2) fails
            for target in candidates[:2]:
                if time.time() >= deadline:
                    break
                if (
                    target.row is not None
                    and target.col is not None
                    and 0 <= target.row < len(PLAYER_HEX_ROWS)
                    and 0 <= target.col < len(PLAYER_HEX_ROWS[target.row])
                ):
                    tx, ty = PLAYER_HEX_ROWS[target.row][target.col]
                else:
                    tx, ty = target.x, target.y

                logger.info(
                    f"[BOARD] star swap: {label_b} bench[{bu.slot_idx}] -> "
                    f"{target.star}* hex({target.row},{target.col})"
                )
                # Aim slightly below hex centre (troop feet/base) where Merge Tactics
                # reliably accepts bench->board swap drops.
                t_drag1 = time.monotonic()
                self._drag(bx, by + BENCH_GRAB_DY, tx, ty + 16, duration_ms=DRAG_DURATION_MS)
                swapped_ok = True
                if time.time() < deadline - 0.5:
                    def _swap_settled(f):
                        if f is None:
                            return True
                        if self.reader.phase(f) != "deploy":
                            return True
                        after_u = self.reader.board_units(f)
                        return not any(
                            u.row == target.row and u.col == target.col and u.star < bu.star
                            for u in after_u
                        )

                    _, settled1 = wait_for_frame(
                        self.adb,
                        _swap_settled,
                        timeout_s=0.65,
                        poll_s=0.05,
                        min_wait_s=0.08 if is_fast_transport(self.adb) else 0.0,
                        after_ts=t_drag1,
                        fallback_sleep_s=0.0,
                    )
                    if not settled1:
                        # Retry directly onto the troop body derived from its live
                        # health bar (centered on the hex feet at bar_y + 138).
                        retry_x = int(target.bar_x + 30) if target.bar_x else tx
                        retry_y = min(1218, int(target.bar_y + 138)) if target.bar_y else (ty + 24)
                        logger.info(
                            f"[BOARD] star swap retry (slower drag to body): "
                            f"bench[{bu.slot_idx}] -> hex({target.row},{target.col}) "
                            f"({retry_x},{retry_y})"
                        )
                        t_drag2 = time.monotonic()
                        self._drag(bx, by - 30, retry_x, retry_y, duration_ms=520)
                        _, swapped_ok = wait_for_frame(
                            self.adb,
                            _swap_settled,
                            timeout_s=0.70,
                            poll_s=0.05,
                            min_wait_s=0.08 if is_fast_transport(self.adb) else 0.0,
                            after_ts=t_drag2,
                            fallback_sleep_s=0.0,
                        )
                used_board_hexes.add((target.row, target.col))
                if swapped_ok:
                    used_bench_slots.add(bu.slot_idx)
                    if bu_name:
                        state.board_map[(target.row, target.col)] = bu_name
                    else:
                        state.board_map.pop((target.row, target.col), None)
                    actions["star_swaps"] += 1
                    swapped_any = True
                    # IMMEDIATE safety pull-back after star swap: if a ranged carry
                    # (`musketeer`, `magic_archer`, `dart_goblin`, ...) just swapped
                    # onto row 0-1, tuck it into an open backline hex right away!
                    if (
                        bu_name
                        and troop_role(bu_name) == "back"
                        and target.row is not None
                        and target.row <= 1
                        and time.time() < deadline - 0.5
                    ):
                        safe_dest = self._best_empty_hex(
                            "back", occupied_hexes, scout_intel=state.scout_intel
                        )
                        if safe_dest is not None and safe_dest[0] > target.row:
                            dr, dc, dx, dy = safe_dest
                            rx, ry = PLAYER_HEX_ROWS[target.row][target.col]
                            logger.info(
                                f"[BOARD] immediate pull-back ranged {bu_name} "
                                f"({target.row},{target.col}) -> back ({dr},{dc})"
                            )
                            self._drag(rx, ry, dx, dy)
                            occupied_hexes.discard((target.row, target.col))
                            occupied_hexes.add((dr, dc))
                            state.board_map.pop((target.row, target.col), None)
                            state.board_map[(dr, dc)] = bu_name
                            actions["repositions"] += 1
                    break
                logger.warning(
                    f"[BOARD] star swap FAILED twice: bench[{bu.slot_idx}] -> "
                    f"hex({target.row},{target.col}) bar=({target.bar_x},{target.bar_y})"
                )
            if not swapped_any:
                used_bench_slots.add(bu.slot_idx)

        if actions["star_swaps"] > 0 and time.time() < deadline:
            screen = self.adb.screenshot()
            if self.reader.phase(screen) != "deploy":
                return actions
            board_units = self.reader.board_units(screen)
            bench_units = self.reader.bench_units_detected(screen)
            occupied_hexes = self._occupied_hexes(screen, board_units)
            self._prune_board_map(state, occupied_hexes)

        # --- Step 3: Same-star smart value/synergy swap (Pivot / Round 2+) ---
        if (
            state.pivoted
            and bench_units
            and board_units
            and time.time() < deadline - 0.5
        ):
            # Score bench vs board using ONLY units actually on the board when
            # board_map has entries (prevents bench duplicates from zeroing out
            # synergy scores of a 5-cost Archer Queen 2* sitting on bench!).
            board_active = list(dict.fromkeys(state.board_map.values())) or state.active_troops()
            carries = state.carry_troops()
            dup_hexes = self._duplicate_board_hexes(board_units, state.board_map)
            board_max_star = {}
            for fu in board_units:
                nm = state.board_map.get((fu.row, fu.col))
                if nm:
                    board_max_star[nm] = max(board_max_star.get(nm, 0), fu.star)
            best_bench = None  # (power, bu, name)
            inspected_bench = 0
            for bu in sorted(bench_units, key=lambda u: -u.star):
                if bu.slot_idx in used_bench_slots or inspected_bench >= 2:
                    continue
                if time.time() >= deadline - 1.2:
                    break
                inspected_bench += 1
                name = bench_name_cache.get(bu.slot_idx)
                if name is None:
                    name = self._identify_cell(bu.x, bu.y)
                    if name is not None and self.dataset_collector is not None:
                        self.dataset_collector.record_unit(
                            screen,
                            name,
                            bu.x,
                            bu.y,
                            zone="bench",
                            match_id=state.match_id,
                            round_num=state.round_num,
                            pos_key=("bench", bu.slot_idx),
                            frame_key=f"{state.match_id}_R{state.round_num}_own",
                        )
                if name is None or name in state.pending_sell or name in state.excess_sell_bench:
                    continue
                # Never deploy a duplicate of a troop already fighting at >= star!
                if board_max_star.get(name, 0) >= bu.star:
                    if board_max_star.get(name, 0) >= 3 or state.copies.get(name, 0) >= 4:
                        state.excess_sell_bench.add(name)
                    continue
                eff_b_star = max(bu.star, state.star(name)) if name not in board_active else bu.star
                pwr = combat_power(name, eff_b_star, board_active, carries)
                # P4 Neural Surrogate live boost: capture non-linear 2/4/6 trait spikes
                # when swapping `name` onto the known board!
                if (
                    self.surrogate is not None
                    and self.surrogate.ready
                    and len(state.board_map) >= 3
                ):
                    try:
                        import numpy as np
                        from core.combat_surrogate import encode_team

                        cur_team = [
                            (nm, max(1, state.star(nm)))
                            for nm in dict.fromkeys(state.board_map.values())
                        ]
                        embs = [encode_team(cur_team, rounds_lost=state.loss_bonuses)]
                        for idx_rep in range(len(cur_team)):
                            if cur_team[idx_rep][1] <= eff_b_star:
                                alt = list(cur_team)
                                alt[idx_rep] = (name, eff_b_star)
                                embs.append(encode_team(alt, rounds_lost=state.loss_bonuses))
                        if len(embs) > 1:
                            p_arr, _ = self.surrogate.evaluate_boards_vs_meta(
                                np.stack(embs, axis=0), round_num=state.round_num
                            )
                            best_dp = float(np.max(p_arr[1:]) - p_arr[0])
                            if best_dp > 0.02:
                                pwr += 65.0 * best_dp
                    except Exception:
                        pass
                if pwr >= MIN_BENCH_UPGRADE_POWER and (
                    best_bench is None or pwr > best_bench[0]
                ):
                    best_bench = (pwr, bu, name)

            if best_bench is not None and time.time() < deadline - 0.5:
                b_pwr, bu, b_name = best_bench
                board_names_known = set(state.board_map.values())
                bu_eff_star = (
                    max(bu.star, state.star(b_name))
                    if b_name not in board_names_known
                    else bu.star
                )
                weakest_board = None  # (power, fu, name, true_star, is_dup, primary_star)

                # First check already-known units in state.board_map (0 taps!)
                # HARD GUARD: NEVER replace a non-duplicate unit whose star is
                # higher than the bench unit, EXCEPT duplicate board copies
                # (which add 0 trait synergy and should go to bench/sell!).
                unknown_candidates = []
                for fu in sorted(board_units, key=lambda u: (0 if (u.row, u.col) in dup_hexes else 1, u.star, -u.row)):
                    if (fu.row, fu.col) in used_board_hexes:
                        continue
                    is_dup = (fu.row, fu.col) in dup_hexes
                    known_pre = state.board_map.get((fu.row, fu.col))
                    is_pending_pre = known_pre in state.pending_sell if known_pre else False
                    if not is_dup and not is_pending_pre and fu.star > bu_eff_star:
                        continue
                    known = state.board_map.get((fu.row, fu.col))
                    if known is not None:
                        is_pending_junk = known in state.pending_sell
                        true_f_star = fu.star if (is_dup or is_pending_junk) else max(fu.star, state.star(known))
                        if not is_dup and not is_pending_junk and (true_f_star > bu_eff_star or true_f_star >= 3):
                            continue
                        f_pwr = combat_power(known, true_f_star, board_active, carries)
                        if is_dup or is_pending_junk:
                            # Duplicate or pending_sell (e.g. Spear Goblin / merge_sell) on board
                            # should be swapped to bench immediately so play() can cash it out!
                            f_pwr *= 0.20
                        cand = (
                            f_pwr,
                            fu,
                            known,
                            true_f_star,
                            is_dup,
                            dup_hexes.get((fu.row, fu.col), 0),
                            is_pending_junk,
                        )
                        if weakest_board is None or cand[0] < weakest_board[0]:
                            weakest_board = cand
                    else:
                        unknown_candidates.append(fu)

                # Inspect up to 3 unknown lowest-star board units if no clear upgrade found yet
                if weakest_board is None or b_pwr < weakest_board[0] + MIN_SWAP_POWER_GAIN:
                    for fu in unknown_candidates[:3]:
                        if time.time() >= deadline - 0.4:
                            break
                        f_name = self._identify_cell(fu.x, fu.y)
                        if f_name is None:
                            continue
                        if self.dataset_collector is not None:
                            self.dataset_collector.record_unit(
                                screen,
                                f_name,
                                fu.x,
                                fu.y,
                                zone="board",
                                match_id=state.match_id,
                                round_num=state.round_num,
                                pos_key=(fu.row, fu.col),
                                frame_key=f"{state.match_id}_R{state.round_num}_own",
                            )
                        state.board_map[(fu.row, fu.col)] = f_name
                        dup_hexes = self._duplicate_board_hexes(board_units, state.board_map)
                        is_dup = (fu.row, fu.col) in dup_hexes
                        is_pending_junk = f_name in state.pending_sell
                        true_f_star = fu.star if (is_dup or is_pending_junk) else max(fu.star, state.star(f_name))
                        if not is_dup and not is_pending_junk and (true_f_star > bu_eff_star or true_f_star >= 3):
                            continue
                        f_pwr = combat_power(f_name, true_f_star, board_active, carries)
                        if is_dup or is_pending_junk:
                            f_pwr *= 0.20
                        cand = (
                            f_pwr,
                            fu,
                            f_name,
                            true_f_star,
                            is_dup,
                            dup_hexes.get((fu.row, fu.col), 0),
                            is_pending_junk,
                        )
                        if weakest_board is None or cand[0] < weakest_board[0]:
                            weakest_board = cand

                if weakest_board is not None and b_pwr >= weakest_board[0] + (
                    0.0 if (weakest_board[4] or weakest_board[6]) else MIN_SWAP_POWER_GAIN
                ):
                    f_pwr, fu, f_name, true_f_star, is_dup, primary_star, is_pending_junk = weakest_board
                    dup_tag = " [DUP->BENCH]" if is_dup else (" [SELL->BENCH]" if is_pending_junk else "")
                    logger.info(
                        f"[BOARD] value swap{dup_tag}: {b_name} ({bu_eff_star}*, p={b_pwr:.0f}) "
                        f"bench[{bu.slot_idx}] -> replaced {f_name} ({true_f_star}*, p={f_pwr:.0f}) "
                        f"at hex({fu.row},{fu.col})"
                    )
                    self._drag(bu.x, bu.y + BENCH_GRAB_DY, fu.x, fu.y)
                    state.board_map[(fu.row, fu.col)] = b_name
                    actions["value_swaps"] += 1
                    if is_dup:
                        # If the primary copy is ALREADY 3*, cash out this excess
                        # duplicate for elixir; if only 2* (waiting for 3*), KEEP
                        # the 1* safely on the bench (never mark pending_sell)!
                        if primary_star >= 3 or state.copies.get(f_name, 0) >= 4:
                            state.excess_sell_bench.add(f_name)
                    elif true_f_star == 1 and not state.is_protected(f_name):
                        state.pending_sell.add(f_name)
                    # IMMEDIATE safety pull-back: if a ranged carry (`magic_archer`,
                    # `firecracker`, `executioner`, ...) just replaced a frontline
                    # unit (row 0-1), move it to a safe backline hex right now
                    # instead of risking Step 4 running out of budget!
                    if troop_role(b_name) == "back" and fu.row is not None and fu.row <= 1:
                        safe_dest = self._best_empty_hex(
                            "back", occupied_hexes, scout_intel=state.scout_intel
                        )
                        if safe_dest is not None and safe_dest[0] > fu.row:
                            dr, dc, dx, dy = safe_dest
                            rx, ry = PLAYER_HEX_ROWS[fu.row][fu.col]
                            logger.info(
                                f"[BOARD] immediate pull-back ranged {b_name} "
                                f"({fu.row},{fu.col}) -> back ({dr},{dc})"
                            )
                            self._drag(rx, ry, dx, dy)
                            occupied_hexes.discard((fu.row, fu.col))
                            occupied_hexes.add((dr, dc))
                            state.board_map.pop((fu.row, fu.col), None)
                            state.board_map[(dr, dc)] = b_name
                            board_units = [
                                replace(u, row=dr, col=dc, x=dx, y=dy) if u is fu else u
                                for u in board_units
                            ]
                            actions["repositions"] += 1
                        else:
                            # No empty back hex: swap directly with a backline tank/mid!
                            swap_back = next(
                                (
                                    (r, c, nm)
                                    for (r, c), nm in state.board_map.items()
                                    if r >= 2 and troop_role(nm) in ("front", "mid")
                                ),
                                None,
                            )
                            if swap_back is not None:
                                br, bc, b_nm = swap_back
                                rx, ry = PLAYER_HEX_ROWS[fu.row][fu.col]
                                tx2, ty2 = PLAYER_HEX_ROWS[br][bc]
                                logger.info(
                                    f"[BOARD] immediate role swap: {b_name} ({fu.row},{fu.col}) "
                                    f"<-> {b_nm} ({br},{bc})"
                                )
                                self._drag(rx, ry, tx2, ty2)
                                state.board_map[(fu.row, fu.col)] = b_nm
                                state.board_map[(br, bc)] = b_name
                                actions["repositions"] += 1

        # --- Step 4: Full-board Frontline / Mid / Backline positioning audit ---
        if state.pivoted and board_units and time.time() < deadline - 0.4:
            self._optimize_positioning(
                board_units, occupied_hexes, state, deadline, actions
            )

        return actions

    def _optimize_positioning(self, board_units, occupied_hexes, state, deadline, actions):
        """Ensure tanks hold row 0, melee DPS hold row 1, and ranged sit in row 3 corners.

        Uses `state.board_map` first (0 taps!) and probes up to 2 unknown units
        standing on row 0 (frontline) or row 3 (backline) when budget allows.
        """
        unit_by_hex = {(u.row, u.col): u for u in board_units if u.row is not None}

        # Probe up to 3 unknown units on exposed rows (row 0 frontline first, then row 3)
        # so auto-deployed ranged carries (e.g. Executioner / Magic Archer) are caught!
        probed = 0
        probe_order = sorted(
            [u for u in board_units if (u.row, u.col) not in state.board_map],
            key=lambda u: (0 if u.row == 0 else (1 if u.row == 3 else 2), u.col),
        )
        for fu in probe_order:
            if probed >= 3 or time.time() >= deadline - 0.6:
                break
            if fu.row not in (0, 3):
                continue
            probed += 1
            name = self._identify_cell(fu.x, fu.y)
            if name is not None:
                state.board_map[(fu.row, fu.col)] = name

        # Build lists of mispositioned units using persistent board_map
        exposed_ranged = []  # (row, col, name) with role='back' in row 0 or 1
        backline_tanks = []  # (row, col, name) with role='front' in row 2 or 3
        backline_mids = []   # (row, col, name) with role='mid' in row 2 or 3
        front_mid_dps = []   # (row, col, name) with role='mid' in row 0
        front_tanks_count = 0

        for (r, c), name in list(state.board_map.items()):
            if (r, c) not in unit_by_hex:
                continue
            role = troop_role(name)
            if role == "back" and r <= 1:
                exposed_ranged.append((r, c, name))
            elif role == "front":
                if r == 0:
                    front_tanks_count += 1
                elif r >= 2:
                    backline_tanks.append((r, c, name))
            elif role == "mid":
                if r == 0:
                    front_mid_dps.append((r, c, name))
                elif r >= 2:
                    backline_mids.append((r, c, name))

        # Sort most urgent first (ranged on row 0 before row 1; tanks on row 3 before row 2)
        exposed_ranged.sort(key=lambda x: x[0])
        backline_tanks.sort(key=lambda x: -x[0])
        backline_mids.sort(key=lambda x: -x[0])

        moves_done = 0

        # Priority 1: Direct 1-swipe swap between an exposed ranged unit & a backline tank!
        while (
            exposed_ranged
            and backline_tanks
            and moves_done < MAX_REPOSITIONS_PER_ROUND
            and time.time() < deadline
        ):
            rr, rc, r_name = exposed_ranged.pop(0)
            tr, tc, t_name = backline_tanks.pop(0)
            rx, ry = PLAYER_HEX_ROWS[rr][rc]
            tx, ty = PLAYER_HEX_ROWS[tr][tc]
            logger.info(
                f"[BOARD] role swap: tank {t_name} ({tr},{tc}) <-> ranged {r_name} ({rr},{rc})"
            )
            self._drag(tx, ty, rx, ry)
            state.board_map[(rr, rc)] = t_name
            state.board_map[(tr, tc)] = r_name
            if rr == 0:
                front_tanks_count += 1
            moves_done += 1
            actions["repositions"] += 1

        # Priority 2: Move remaining exposed ranged carries into safe row 3 corners
        # (or swap with a backline mid unit if no empty back hex exists)
        for rr, rc, r_name in exposed_ranged:
            if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= deadline:
                break
            dest = self._best_empty_hex("back", occupied_hexes, scout_intel=state.scout_intel)
            if dest is not None and dest[0] > rr:
                dr, dc, dx, dy = dest
                rx, ry = PLAYER_HEX_ROWS[rr][rc]
                logger.info(
                    f"[BOARD] repositioned ranged {r_name} ({rr},{rc}) -> back corner ({dr},{dc})"
                )
                self._drag(rx, ry, dx, dy)
                occupied_hexes.discard((rr, rc))
                occupied_hexes.add((dr, dc))
                state.board_map.pop((rr, rc), None)
                state.board_map[(dr, dc)] = r_name
                moves_done += 1
                actions["repositions"] += 1
            elif backline_mids:
                mr, mc, m_name = backline_mids.pop(0)
                rx, ry = PLAYER_HEX_ROWS[rr][rc]
                mx, my = PLAYER_HEX_ROWS[mr][mc]
                logger.info(
                    f"[BOARD] role swap: mid {m_name} ({mr},{mc}) <-> ranged {r_name} ({rr},{rc})"
                )
                self._drag(mx, my, rx, ry)
                state.board_map[(rr, rc)] = m_name
                state.board_map[(mr, mc)] = r_name
                moves_done += 1
                actions["repositions"] += 1

        # Priority 2b: Counter-position a backline carry sitting on the enemy's
        # heavy side -> dodge to the opposite empty backline corner!
        heavy = (state.scout_intel or {}).get("heavy_side")
        if heavy in ("left", "right") and moves_done < MAX_REPOSITIONS_PER_ROUND and time.time() < deadline:
            danger_cols = (0, 1) if heavy == "left" else (3, 4)
            safe_cols = (4, 3) if heavy == "left" else (0, 1)
            for (r, c), name in list(state.board_map.items()):
                if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= deadline:
                    break
                if (r, c) not in unit_by_hex or troop_role(name) != "back":
                    continue
                if r >= 2 and c in danger_cols:
                    dest = next(
                        ((3, sc) for sc in safe_cols if (3, sc) not in occupied_hexes),
                        None,
                    )
                    if dest is not None:
                        dr, dc = dest
                        rx, ry = PLAYER_HEX_ROWS[r][c]
                        dx, dy = PLAYER_HEX_ROWS[dr][dc]
                        logger.info(
                            f"[BOARD] counter-dodge ranged {name} ({r},{c}) -> safe corner ({dr},{dc}) vs heavy {heavy}"
                        )
                        self._drag(rx, ry, dx, dy)
                        occupied_hexes.discard((r, c))
                        occupied_hexes.add((dr, dc))
                        state.board_map.pop((r, c), None)
                        state.board_map[(dr, dc)] = name
                        moves_done += 1
                        actions["repositions"] += 1

        # Priority 3: Push backline tanks onto open row 0 frontline hexes (facing enemy heavy side)
        for tr, tc, t_name in backline_tanks:
            if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= deadline:
                break
            dest = self._best_empty_hex("front", occupied_hexes, scout_intel=state.scout_intel)
            if dest is None or dest[0] >= tr:
                continue
            dr, dc, dx, dy = dest
            tx, ty = PLAYER_HEX_ROWS[tr][tc]
            logger.info(
                f"[BOARD] repositioned tank {t_name} ({tr},{tc}) -> frontline ({dr},{dc})"
            )
            self._drag(tx, ty, dx, dy)
            occupied_hexes.discard((tr, tc))
            occupied_hexes.add((dr, dc))
            state.board_map.pop((tr, tc), None)
            state.board_map[(dr, dc)] = t_name
            if dr == 0:
                front_tanks_count += 1
            moves_done += 1
            actions["repositions"] += 1

        # Priority 4: Tuck soft melee DPS (Mini PEKKA/Bandit) behind row 0 tanks onto row 1
        if front_tanks_count >= 2:
            for mr, mc, m_name in front_mid_dps:
                if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= deadline:
                    break
                dest = self._best_empty_hex("mid", occupied_hexes)
                if dest is None or dest[0] != 1:
                    continue
                dr, dc, dx, dy = dest
                mx, my = PLAYER_HEX_ROWS[mr][mc]
                logger.info(
                    f"[BOARD] tucked melee DPS {m_name} ({mr},{mc}) -> mid row ({dr},{dc})"
                )
                self._drag(mx, my, dx, dy)
                occupied_hexes.discard((mr, mc))
                occupied_hexes.add((dr, dc))
                state.board_map.pop((mr, mc), None)
                state.board_map[(dr, dc)] = m_name
                moves_done += 1
                actions["repositions"] += 1

        # Priority 5 (P2 PlacementSolver): polish anti-AoE, corner-dodge, and
        # assassin alignment using only mapped or confirmed-empty hexes (0 taps!).
        mapped_board = {
            pos: name for pos, name in state.board_map.items()
            if pos in unit_by_hex
        }
        if (
            len(mapped_board) >= 2
            and moves_done < MAX_REPOSITIONS_PER_ROUND
            and time.time() < deadline
        ):
            stars = {name: state.star(name) for name in mapped_board.values()}
            plan = solve_placement_sim(
                list(mapped_board.values()),
                stars=stars,
                scout_intel=state.scout_intel,
                current_map=mapped_board,
                max_moves=MAX_REPOSITIONS_PER_ROUND - moves_done,
            )
            gain = (
                plan["score"] - plan["current_score"]
                if plan["current_score"] is not None
                else 0.0
            )
            min_gain = 1.0 if plan.get("mode") == "micro_sim_2d" else 6.0
            if gain >= min_gain and plan["swaps"]:
                for (sr, sc), (dr, dc) in plan["swaps"]:
                    if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= deadline:
                        break
                    # Never drag onto an unmapped occupied hex (triple anti-overwrite lock)
                    if (dr, dc) in occupied_hexes and (dr, dc) not in mapped_board:
                        continue
                    src_name = state.board_map.get((sr, sc))
                    if not src_name:
                        continue
                    sx, sy = PLAYER_HEX_ROWS[sr][sc]
                    dx, dy = PLAYER_HEX_ROWS[dr][dc]
                    dst_name = state.board_map.get((dr, dc))
                    logger.info(
                        f"[BOARD] solver {plan['strategy']} (+{gain:.1f}): "
                        f"{src_name} ({sr},{sc}) <-> {dst_name or 'empty'} ({dr},{dc})"
                    )
                    self._drag(sx, sy, dx, dy)
                    if dst_name is not None:
                        state.board_map[(sr, sc)] = dst_name
                        state.board_map[(dr, dc)] = src_name
                        mapped_board[(sr, sc)] = dst_name
                        mapped_board[(dr, dc)] = src_name
                    else:
                        occupied_hexes.discard((sr, sc))
                        occupied_hexes.add((dr, dc))
                        state.board_map.pop((sr, sc), None)
                        state.board_map[(dr, dc)] = src_name
                        mapped_board.pop((sr, sc), None)
                        mapped_board[(dr, dc)] = src_name
                    moves_done += 1
                    actions["repositions"] += 1
