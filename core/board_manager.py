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
from itertools import combinations
import logging
import math
import time

import cv2
import numpy as np

from config.board_layout import (
    BENCH_CELLS,
    HEALTH_BAR_TO_BODY_DY,
    ITEM_EQUIP_DIFF_MIN,
    ITEM_TRAY_CENTER,
    ITEM_TRAY_RECT,
    ITEM_TRAY_RETRY_CENTER,
    PANEL_CLOSE_TAP,
    PLAYER_HEX_ROWS,
)
from config.traits import THRESHOLDS, TROOP_TRAITS, trait_counts
from config.unit_roles import PREFERRED_HEXES, combat_power, troop_role
from core.placement_solver import (
    _extract_minimal_swaps,
    last_look_enabled,
    last_look_optimize,
    solve_placement_nash_1v1,
    solve_placement_sim,
)
from core.state_grounding import reconcile_state_with_perception
from core.ui_wait import is_fast_transport, wait_for_frame

logger = logging.getLogger(__name__)

DRAG_DURATION_MS = 520
BENCH_GRAB_DY = -25  # grab troop torso center on wooden bench (above plank bottom)
MIN_BENCH_UPGRADE_POWER = 28.0
MIN_SWAP_POWER_GAIN = 8.0
MAX_REPOSITIONS_PER_ROUND = 2

_TANK_EQUIP_IDS = frozenset({
    "equipment_shield",
    "legendary_equipment_shield",
    "equipment_blessing",
    "equipment_jar",
    "equipment_potion",
    "equipment_hook",
    "equipment_harpoon",
})
_BACKLINE_EQUIP_IDS = frozenset({
    "equipment_cape",
    "equipment_cloak",
    "equipment_wings",
    "legendary_equipment_dagger",
    "equipment_lance",
    "legendary_equipment_lance",
})
_MELEE_EQUIP_IDS = frozenset({
    "equipment_axe",
    "legendary_equipment_axe",
    "equipment_sword",
})


def is_equippable_reward(reward_id):
    """Return True if a claimed quest reward lands in the item tray and must be dragged onto a troop."""
    if not reward_id or not isinstance(reward_id, str):
        return False
    return (
        reward_id in ("equipment", "legendary_equipment", "trait_emblem")
        or reward_id.startswith("equipment_")
        or reward_id.startswith("legendary_equipment_")
        or reward_id.startswith("trait_emblem_")
    )


def _tray_core_patch(screen):
    """Extract the inner core of `ITEM_TRAY_RECT` (excludes shop card border) for drag verification."""
    if screen is None or not hasattr(screen, "shape"):
        return None
    h, w = screen.shape[:2]
    x0, y0, x1, y1 = ITEM_TRAY_RECT
    if x1 > w or y1 > h:
        return None
    pw, ph = x1 - x0, y1 - y0
    cx0 = x0 + int(round(pw * 0.15))
    cx1 = x0 + int(round(pw * 0.85))
    cy0 = y0 + int(round(ph * 0.15))
    cy1 = y0 + int(round(ph * 0.80))
    return screen[cy0:cy1, cx0:cx1]


def _tray_core_diff(before_patch, after_screen):
    """Mean absolute BGR pixel difference inside the item tray core, or None if unreadable."""
    if before_patch is None or after_screen is None:
        return None
    after_patch = _tray_core_patch(after_screen)
    if after_patch is None or after_patch.shape != before_patch.shape:
        return None
    import numpy as np
    return float(np.abs(before_patch.astype(np.float32) - after_patch.astype(np.float32)).mean())


def _item_tray_has_item(screen):
    """Return True if a floating equipment/emblem icon is visually present in `ITEM_TRAY_RECT`.

    Calibrated on live 900x1600 Season 12 captures (35x SNR):
    - Occupied tray (blue rounded item frame): `blue_ratio = 0.146 .. 0.331`, `wood_ratio <= 0.048`
    - Empty tray (textured bare wooden bench): `blue_ratio = 0.002 .. 0.004`, `wood_ratio = 0.114 .. 0.229`, `std >= 15`
    Returns `True` on synthetic/mock frames (e.g. uniform solid color test boxes) so unit tests remain unaffected.
    """
    if (
        not isinstance(screen, np.ndarray)
        or screen.ndim != 3
        or screen.shape[0] < 1400
        or screen.shape[1] < 800
    ):
        return True
    x0, y0, x1, y1 = ITEM_TRAY_RECT
    if x1 > screen.shape[1] or y1 > screen.shape[0]:
        return True
    roi = screen[y0:y1, x0:x1]
    if roi.size == 0 or float(roi.std()) < 10.0:
        return True
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue_mask = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 125)
        & (hsv[:, :, 1] >= 90)
        & (hsv[:, :, 2] >= 90)
    )
    if float(blue_mask.mean()) >= 0.04:
        return True
    wood_mask = (
        (hsv[:, :, 0] >= 10)
        & (hsv[:, :, 0] <= 26)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 1] <= 215)
        & (hsv[:, :, 2] >= 95)
        & (hsv[:, :, 2] <= 215)
    )
    return float(wood_mask.mean()) < 0.09


def choose_item_bearer(item_id, board_units, state, already_equipped_positions=None):
    """Pick the best live board troop to receive an Equipment or Trait Emblem.

    - Never targets `trait_dummy`.
    - For `trait_emblem_<trait>`, strictly prefers troops that do NOT already carry `<trait>`.
    - For tank items (Maiden's/Legendary Shield, Blessing, Jar, Hook), prefers frontline tanks.
    - For ranged/carry items (Cape, Dagger, Lance), prefers backline/mid carries.
    - For cleave items (Valkyrie's/Legendary Axe), prefers melee front/mid troops.
    """
    if not board_units:
        return None
    already = set(already_equipped_positions or ())
    emblem_trait = None
    if item_id and item_id.startswith("trait_emblem_"):
        emblem_trait = item_id[len("trait_emblem_"):]

    candidates = []
    for fu in board_units:
        pos = (fu.row, fu.col) if (fu.row is not None and fu.col is not None) else None
        name = state.board_map.get(pos) if (state is not None and pos is not None) else None
        if name == "trait_dummy":
            continue
        star = max(fu.star, state.star(name)) if (state is not None and name) else fu.star
        power = combat_power(name, star=star) if name else float(star * 25.0)
        role = troop_role(name) if name else ("front" if (fu.row is not None and fu.row <= 1) else "back")
        fresh_bonus = 1 if (pos not in already) else 0

        if emblem_trait is not None:
            has_trait = bool(name and emblem_trait in TROOP_TRAITS.get(name, ()))
            # Prefer a troop that actually gains the new trait (highest star & power)
            score = (0 if has_trait else 1, fresh_bonus, star, power)
        elif item_id in _TANK_EQUIP_IDS:
            role_rank = 2 if role == "front" else (1 if role == "mid" else 0)
            score = (role_rank, star, fresh_bonus, power)
        elif item_id in _BACKLINE_EQUIP_IDS:
            role_rank = 2 if role == "back" else (1 if role == "mid" else 0)
            score = (role_rank, star, fresh_bonus, power)
        elif item_id in _MELEE_EQUIP_IDS:
            role_rank = 2 if role in ("mid", "front") else 0
            score = (role_rank, star, fresh_bonus, power)
        else:
            # P.E.K.K.A's Sword or generic equipment: put on highest-star/power carry
            score = (star, fresh_bonus, power)

        candidates.append((score, fu, name, pos))

    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_fu, _, _ = candidates[0]
    return best_fu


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
    def __init__(
        self,
        reader,
        adb,
        dataset_collector=None,
        surrogate=None,
        async_runner=None,
        flight_recorder=None,
    ):
        self.reader = reader
        self.adb = adb
        self.dataset_collector = dataset_collector
        self.surrogate = surrogate
        self.async_runner = async_runner
        self.flight_recorder = flight_recorder
        self._prefetched_placement = None
        self._fast_1v1 = False

    @staticmethod
    def _bench_grab_point(bu):
        """Return reliable plank torso grab `(gx, gy)` from canonical `BENCH_CELLS`.

        Never use raw `bu.y + BENCH_GRAB_DY`: tall units (Dark Prince, Mega Knight,
        PEKKA) have high health bars at y=1135..1180 so subtracting 25px drags empty
        arena grass above the bench instead of the troop!
        """
        if bu.slot_idx is not None and 0 <= bu.slot_idx < len(BENCH_CELLS):
            bx, by = BENCH_CELLS[bu.slot_idx]
            gx = bx if abs(bu.x - bx) <= 50 else bu.x
            return gx, by + BENCH_GRAB_DY
        return bu.x, bu.y + BENCH_GRAB_DY

    @staticmethod
    def _hex_drop_point(fu):
        """Return canonical hex center `(tx, ty)` for a board unit `fu`."""
        if (
            fu.row is not None
            and fu.col is not None
            and 0 <= fu.row < len(PLAYER_HEX_ROWS)
            and 0 <= fu.col < len(PLAYER_HEX_ROWS[fu.row])
        ):
            return PLAYER_HEX_ROWS[fu.row][fu.col]
        return fu.x, fu.y

    @staticmethod
    def _hex_grab_point(row, col):
        """Return reliable torso grab point `(gx, gy)` for dragging a board troop at `(row, col)`.

        Row 3 sits directly above the wooden bench lip (`y=1248`), so grabbing 20px
        higher (on the troop's torso) prevents drags from slipping onto the bench!
        """
        hx, hy = PLAYER_HEX_ROWS[row][col]
        return hx, (hy - 20 if row == 3 else hy - 8)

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

        # Lot 2 (Neal 03:55, 18:46): Ghost round (next opponent is already eliminated)
        # -> mark `state.next_opp_is_ghost = True` and skip tapping a dead portrait!
        # Belt-and-suspenders: also cross-check `state._all_hps[opp_slot] == 0`.
        opp_slot = matchup.get("opp_slot")
        all_hps = getattr(state, "_all_hps", None)
        opp_zero_hp = (
            all_hps is not None
            and opp_slot is not None
            and 0 <= opp_slot < len(all_hps)
            and all_hps[opp_slot] == 0
        )
        if matchup.get("opp_is_ghost") or opp_zero_hp:
            state.next_opp_is_ghost = True
            state.scouted_round = state.round_num
            state.scout_threat_high = False
            logger.info(
                f"[SCOUT] R{state.round_num} next opp (slot {opp_slot}) is GHOST (eliminated) "
                f"-> enabling greedy econ hold"
            )
            return {"opp_is_ghost": True, "opp_slot": opp_slot}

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
        frame, name = wait_for_frame(
            self.adb,
            lambda f: self.reader.identify_unit(f),
            timeout_s=0.65,
            poll_s=0.07,
            min_wait_s=0.10,
            after_ts=t_tap,
            fallback_sleep_s=0.22,
        )
        # Always close any potentially opened troop info panel (even when SIFT
        # returns None on an unrecognized skin/dummy) so it never blocks vision!
        should_close = name is not None or (
            frame is not None and self.reader.phase(frame) == "deploy"
        )
        if should_close:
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

    @staticmethod
    def _patch_delta(frame_a, frame_b, cx, cy, half=38):
        """Mean absolute BGR pixel diff around `(cx, cy)` (`< 0.1 ms`), or `None` if unavailable."""
        if (
            not isinstance(frame_a, np.ndarray)
            or not isinstance(frame_b, np.ndarray)
            or frame_a.shape != frame_b.shape
            or frame_a.ndim < 2
        ):
            return None
        h, w = frame_a.shape[:2]
        sx, sy = w / 900.0, h / 1600.0
        px = int(round(cx * sx)) if w != 900 else int(round(cx))
        py = int(round(cy * sy)) if h != 1600 else int(round(cy))
        rad = max(12, int(round(half * max(sx, sy))))
        x0, y0 = max(0, px - rad), max(0, py - rad)
        x1, y1 = min(w, px + rad), min(h, py + rad)
        if x1 <= x0 or y1 <= y0:
            return None
        diff = cv2.absdiff(frame_a[y0:y1, x0:x1], frame_b[y0:y1, x0:x1])
        return float(diff.mean())

    def _verified_drag(
        self,
        x1,
        y1,
        x2,
        y2,
        pre_screen=None,
        duration_ms=DRAG_DURATION_MS,
        retry_on_fail=True,
        min_delta=7.5,
        deadline=None,
    ):
        """Execute a drag and verify visual change under live fast `scrcpy` transport.

        Returns `(confirmed: bool, post_screen)`. Under slow ADB or mock non-ndarray
        test frames, degrades transparently to `self._drag()` with zero extra latency.
        """
        t_drag = time.monotonic()
        self._drag(x1, y1, x2, y2, duration_ms=duration_ms)
        if (
            not is_fast_transport(self.adb)
            or not isinstance(pre_screen, np.ndarray)
            or not hasattr(self.adb, "screenshot")
        ):
            return True, pre_screen

        def _moved(f):
            if f is None or not isinstance(f, np.ndarray):
                return False
            if self.reader.phase(f) != "deploy":
                return "phase"
            d_dst = self._patch_delta(pre_screen, f, x2, y2)
            d_src = self._patch_delta(pre_screen, f, x1, y1)
            if (d_dst is not None and d_dst >= min_delta) or (
                d_src is not None and d_src >= min_delta
            ):
                return "moved"
            return False

        post_scr, ev = wait_for_frame(
            self.adb,
            _moved,
            timeout_s=0.32,
            poll_s=0.04,
            min_wait_s=0.08,
            after_ts=t_drag,
        )
        if ev == "moved":
            return True, post_scr
        if ev == "phase":
            return False, post_scr

        if retry_on_fail and (deadline is None or time.time() < deadline - 0.55):
            logger.info(
                f"[BOARD] drag ({x1},{y1})->({x2},{y2}) unconfirmed (delta<{min_delta:.0f}); retrying slowly"
            )
            t_retry = time.monotonic()
            self._drag(x1, y1, x2, y2, duration_ms=max(duration_ms, DRAG_DURATION_MS) + 120)
            post_scr, ev2 = wait_for_frame(
                self.adb,
                _moved,
                timeout_s=0.28,
                poll_s=0.04,
                min_wait_s=0.10,
                after_ts=t_retry,
            )
            return ev2 == "moved", post_scr
        return False, post_scr

    def _drag(self, x1, y1, x2, y2, duration_ms=DRAG_DURATION_MS):
        # Binary scrcpy control drags include built-in grab/drop pauses at 60Hz,
        # so standard drags run crisply (~360ms, or ~340ms in 1v1 so fast drags
        # never drop short!), while explicit slow retry drags (> DRAG_DURATION_MS)
        # keep their full duration to stick!
        fast_cap = 340 if self._fast_1v1 else 360
        eff_ms = (
            duration_ms
            if duration_ms > DRAG_DURATION_MS
            else (
                min(duration_ms, fast_cap)
                if getattr(self.adb, "control_active", False)
                else duration_ms
            )
        )
        self.adb.swipe(x1, y1, x2, y2, duration_ms=eff_ms)
        if not is_fast_transport(self.adb):
            time.sleep(0.35)
        else:
            time.sleep(0.06 if self._fast_1v1 else 0.10)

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
            if pos not in unit_star or name == "trait_dummy":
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
        self._prefetched_placement = None
        if screen is None or not allow_deploy:
            return actions
        if self.reader.phase(screen) != "deploy":
            return actions

        self._fast_1v1 = getattr(state, "_alive_count", None) == 2
        eff_budget = float(budget)
        if hasattr(self.reader, "deploy_time_ratio"):
            tr_opt = self.reader.deploy_time_ratio(screen)
            if isinstance(tr_opt, (int, float)) and 0.0 < tr_opt < 0.35:
                eff_budget = max(1.8, min(eff_budget, eff_budget * (float(tr_opt) / 0.35)))
        deadline = time.time() + eff_budget
        board_units = self.reader.board_units(screen)
        bench_units = self.reader.bench_units_detected(screen)
        logger.info(
            f"[BOARD] scan: {len(board_units)} board "
            f"{[(u.row, u.col, f'{u.star}*') for u in board_units]} | "
            f"{len(bench_units)} bench {[(u.slot_idx, f'{u.star}*') for u in bench_units]}"
        )

        # Transient empty-board guard (e.g. Royal Commission flash in M2 R5):
        # if we clearly have >=2 active troops on R2+, re-capture once after 150ms
        # before concluding that battle transition started!
        if (
            not board_units
            and state.round_num >= 2
            and len(state.active_troops()) >= 2
            and time.time() < deadline - 1.0
            and hasattr(self.adb, "screenshot")
        ):
            time.sleep(0.15)
            retry_screen = self.adb.screenshot()
            if retry_screen is not None and self.reader.phase(retry_screen) == "deploy":
                retry_board = self.reader.board_units(retry_screen)
                if retry_board:
                    screen = retry_screen
                    board_units = retry_board
                    bench_units = self.reader.bench_units_detected(retry_screen)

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
                if pu.slot_idx is not None and (
                    (getattr(pu, "source", "crop") != "yolo" and pu.confidence >= 0.72)
                    or pu.confidence >= 0.85
                ):
                    bench_name_cache[pu.slot_idx] = pu.name

        # Ground-truth anti-drift clamp (pre-ONNX safety net): if the arena has
        # >=2 visible units and ZERO gold 3* stars anywhere on board or bench,
        # clamp any phantom 3* (`copies >= 4`) back to 3 — EXCEPT any troop whose
        # mapped hex is still non-empty grass with an occluded health bar!
        detected_hexes = {(u.row, u.col) for u in board_units if u.row is not None}
        occluded_mapped_names = {
            nm for pos, nm in state.board_map.items()
            if pos in occupied_hexes and pos not in detected_hexes
        }
        if (
            len(board_units) >= 2
            and not any(u.star >= 3 for u in board_units)
            and not any(u.star >= 3 for u in bench_units)
        ):
            clamped = []
            for nm, cnt in list(state.copies.items()):
                if cnt >= 4 and nm not in occluded_mapped_names:
                    state.copies[nm] = 3
                    clamped.append(nm)
            if clamped:
                logger.info(
                    f"[GROUND] 0 visual 3* on board+bench -> clamped phantom 3* copies 4->3 for {clamped}"
                )

        # --- Step 1: Deploy strongest bench units into TRULY open board slots FIRST ---
        # Keep `occupied_hexes` strictly for safe empty-hex targeting (never drop on
        # a non-green hex!), and count actual troops as detected bars UNION known
        # `board_map` hexes still visually non-empty (protects an occluded 3* Dark
        # Prince while ensuring orbs/shadows on UNMAPPED empty hexes NEVER fake a
        # full board and leave us fighting 4v6 / 5v6!).
        team_cap = (
            min(6, state.round_num + 1)
            + (1 if state.has_extra_team_size else 0)
            + (1 if getattr(state, "ruler_id", "") == "elixir_loong" else 0)
        )
        # Trait Dummies stand on the arena with a friendly health bar WITHOUT
        # consuming a real troop slot -> add `state.num_dummies` to visual cap!
        visual_board_cap = team_cap + getattr(state, "num_dummies", 0)
        # Track consecutive `optimize()` scans where a `board_map` hex has NO
        # visible health bar. A single missed scan protects a transiently
        # occluded real troop (e.g. 3* Dark Prince under a +1 popup), while
        # >=2 consecutive misses across separate scans prove a stale ghost hex
        # (M5 R5-R6 5v6 fix) -> prune it so it never blocks `open_slots`!
        miss_counts = getattr(state, "_board_map_miss", None)
        if miss_counts is None:
            miss_counts = {}
            state._board_map_miss = miss_counts
        for pos in list(miss_counts):
            if pos not in state.board_map or pos in detected_hexes:
                miss_counts.pop(pos, None)
        stale_ghosts = []
        for pos in list(state.board_map):
            nm_p = state.board_map.get(pos)
            # Bug #5 fix: protect `trait_dummy` AND visually-occupied 3*/4* carries
            # (e.g. occluded 3* Dark Prince at (2,1) in M3 R6) from 2-scan ghost pruning,
            # while still pruning 1*/2* orb/shadow ghosts after 2 scans without a health bar!
            is_occluded_3star = (
                pos in occupied_hexes
                and nm_p is not None
                and state.copies.get(nm_p, 0) >= 4
            )
            if (
                pos not in detected_hexes
                and nm_p != "trait_dummy"
                and not is_occluded_3star
            ):
                miss_counts[pos] = miss_counts.get(pos, 0) + 1
                if miss_counts[pos] >= 2:
                    stale_ghosts.append(pos)
        if stale_ghosts:
            for pos in stale_ghosts:
                state.board_map.pop(pos, None)
                miss_counts.pop(pos, None)
            logger.info(
                f"[BOARD] pruned {len(stale_ghosts)} stale board_map ghost "
                f"hex(es) {stale_ghosts} (>=2 consecutive scans without health bar)"
            )

        confirmed_board_hexes = detected_hexes | (occupied_hexes & set(state.board_map.keys()))
        true_board_count = max(len(board_units), len(confirmed_board_hexes))
        if (
            true_board_count < visual_board_cap
            and len(occupied_hexes) > true_board_count
            and bench_units
            and time.time() < deadline - 0.8
            and hasattr(self.adb, "screenshot")
        ):
            time.sleep(0.14)
            confirm_screen = self.adb.screenshot()
            if confirm_screen is not None and self.reader.phase(confirm_screen) == "deploy":
                confirm_board = self.reader.board_units(confirm_screen)
                if len(confirm_board) > len(board_units):
                    screen = confirm_screen
                    board_units = confirm_board
                    bench_units = self.reader.bench_units_detected(confirm_screen)
                    occupied_hexes = self._occupied_hexes(confirm_screen, board_units)
                    detected_hexes = {(u.row, u.col) for u in board_units if u.row is not None}
                    confirmed_board_hexes = detected_hexes | (
                        occupied_hexes & set(state.board_map.keys())
                    )
                    true_board_count = max(len(board_units), len(confirmed_board_hexes))
        open_slots = (
            0
            if getattr(state, "_board_deploy_full_round", 0) == state.round_num
            else max(0, visual_board_cap - true_board_count)
        )
        if open_slots > 0 and bench_units and time.time() < deadline:
            active = state.active_troops()
            carries = state.carry_troops()
            board_names_known = set(state.board_map.values())
            board_max_star_step1 = {}
            for fu in board_units:
                nm = state.board_map.get((fu.row, fu.col))
                if nm:
                    board_max_star_step1[nm] = max(board_max_star_step1.get(nm, 0), fu.star)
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
                    eff_star = bu.star
                    pwr = 45.0 * eff_star if eff_star >= 2 else 15.0
                    role = "front"
                    label = f"unknown_{eff_star}*"
                elif name in state.pending_sell:
                    continue
                else:
                    # Only inflate a visually 1* badge to `state.star(name)` when `copies`
                    # mathematically implies NO 1* spare exists (`copies in (2, 4, 8)`):
                    # when `copies in (3, 5, 6)`, a real 1* spare coexists with the 2*/3*!
                    cnt_known = state.copies.get(name, 0)
                    st_known = state.star(name)
                    can_inflate = (
                        name not in board_names_known
                        and (bu.star >= 2 or cnt_known in (2, 4, 8))
                    )
                    eff_star = max(bu.star, st_known) if can_inflate else bu.star
                    # Anti-duplicate guard: never deploy a bench copy when a >= star
                    # copy of the exact same troop is already fighting on the board!
                    if board_max_star_step1.get(name, 0) >= eff_star:
                        continue
                    pwr = combat_power(name, eff_star, active, carries)
                    role = troop_role(name)
                    label = name
                deploy_candidates.append((pwr, eff_star, bu, name, role, label))

            deploy_candidates.sort(key=lambda x: -x[0])
            deploy_attempts = 0
            deploy_bounces = 0
            min_board_star_step1 = min((u.star for u in board_units), default=99)
            for _, eff_star, bu, name, role, label in deploy_candidates:
                if open_slots <= 0 or time.time() >= deadline:
                    break
                if name is not None and board_max_star_step1.get(name, 0) >= eff_star:
                    continue
                dest = self._best_empty_hex(
                    role,
                    occupied_hexes,
                    scout_intel=state.scout_intel,
                    is_assassin=(name is not None and "assassin" in TROOP_TRAITS.get(name, ())),
                )
                if dest is None:
                    break
                r, c, hx, hy = dest
                gx, gy = self._bench_grab_point(bu)
                logger.info(
                    f"[BOARD] deploying {label} ({eff_star}*, {role}) from "
                    f"bench[{bu.slot_idx}] -> hex({r},{c})"
                )
                deploy_attempts += 1
                t_dep = time.monotonic()
                self._drag(gx, gy, hx, hy)
                # Under fast scrcpy transport, ALWAYS verify the bench slot vacated
                # strictly AFTER the drag finished (`after_ts=t_after_drag`) even near
                # the budget edge so a full 4/4 or 6/6 board bounce-back never reports
                # a false `deploys=1` and loops 3x on the same bench slot!
                deploy_confirmed = True
                if (
                    is_fast_transport(self.adb)
                    and bu.slot_idx is not None
                    and 0 <= bu.slot_idx < len(BENCH_CELLS)
                    and hasattr(self.reader, "occupied_bench_slots")
                ):
                    t_after_drag = time.monotonic()
                    # Wait >= 0.32s after drag release so a full-board bounce-back
                    # physically lands back on `bench[slot_idx]` before trusting an
                    # empty bench slot (prevents M5 R5-R6 11x infinite quick_deploy loop!).
                    _, dep_ok = wait_for_frame(
                        self.adb,
                        lambda f: (
                            f is None
                            or self.reader.phase(f) != "deploy"
                            or bu.slot_idx not in self.reader.occupied_bench_slots(f)
                        ),
                        timeout_s=0.55,
                        poll_s=0.05,
                        min_wait_s=0.32,
                        after_ts=t_after_drag,
                    )
                    if not dep_ok and len(occupied_hexes) < visual_board_cap:
                        bx_c, by_c = BENCH_CELLS[bu.slot_idx]
                        logger.info(
                            f"[BOARD] retrying deploy {label} from plank center "
                            f"bench[{bu.slot_idx}] -> hex({r},{c})"
                        )
                        self._drag(bx_c, by_c, hx, hy, duration_ms=580)
                        t_after_retry = time.monotonic()
                        _, dep_ok = wait_for_frame(
                            self.adb,
                            lambda f: (
                                f is None
                                or self.reader.phase(f) != "deploy"
                                or bu.slot_idx not in self.reader.occupied_bench_slots(f)
                            ),
                            timeout_s=0.55,
                            poll_s=0.05,
                            min_wait_s=0.32,
                            after_ts=t_after_retry,
                        )
                    deploy_confirmed = bool(dep_ok)

                if not deploy_confirmed:
                    deploy_bounces += 1
                    logger.warning(
                        f"[BOARD] deploy failed for {label} bench[{bu.slot_idx}] -> "
                        f"hex({r},{c}); leaving bench slot unpoisoned for Step 2 swap"
                    )
                    rec = getattr(self, "flight_recorder", None)
                    if rec is not None:
                        rec.record_anomaly_frame(
                            screen,
                            state,
                            "deploy_bounce",
                            f"{label} bench[{bu.slot_idx}]->hex({r},{c})",
                            reader=self.reader,
                            extra={"slot_idx": bu.slot_idx},
                        )
                    # Immediately lock open_slots=0 and transition to Step 2 when:
                    # (a) Bug #5 fix: 1st bounce while arena already looks full
                    #     (`len(occupied_hexes) >= visual_board_cap` or `true_board_count >= visual_board_cap - 1`),
                    # (b) a 3*+ carry bounced and has a lower-star board target to swap onto,
                    # (c) 2 distinct bench units bounced (proves arena is physically full), or
                    # (d) budget is tight (< 1.2s) and a 2*+ bench unit can star-swap in Step 2.
                    has_step2_upgrade = (
                        bu.star >= 2 and min_board_star_step1 < bu.star
                    )
                    visually_full_bounce = (
                        actions["deploys"] == 0
                        and len(occupied_hexes) >= visual_board_cap
                    )
                    if (
                        visually_full_bounce
                        or (bu.star >= 3 and has_step2_upgrade)
                        or deploy_bounces >= 2
                        or (has_step2_upgrade and (deadline - time.time()) < 1.2)
                    ):
                        open_slots = 0
                        if actions["deploys"] == 0:
                            state._board_deploy_full_round = state.round_num
                        break
                    continue

                used_bench_slots.add(bu.slot_idx)
                occupied_hexes.add((r, c))
                if name is not None:
                    if state.copies.get(name, 0) <= 1:
                        for old_p in [p for p, nm in state.board_map.items() if nm == name and p != (r, c)]:
                            state.board_map.pop(old_p, None)
                    state.board_map[(r, c)] = name
                    board_names_known.add(name)
                    board_max_star_step1[name] = max(board_max_star_step1.get(name, 0), eff_star)
                bench_name_cache.pop(bu.slot_idx, None)
                actions["deploys"] += 1
                open_slots -= 1

            if deploy_attempts > 0 and actions["deploys"] == 0:
                # Every bench deploy bounced back -> arena is physically full (4/4 or 6/6
                # with occluded health bar); stop re-attempting deploys this round!
                state._board_deploy_full_round = state.round_num
            if actions["deploys"] > 0 and time.time() < deadline:
                screen = self.adb.screenshot()
                if screen is None or self.reader.phase(screen) != "deploy":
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

            def _is_same_troop_upgrade(u):
                return (
                    bool(bu_name)
                    and state.board_map.get((u.row, u.col)) == bu_name
                    and u.star < bu.star
                )

            if bu_role == "front":
                ordered_board = sorted(
                    board_units,
                    key=lambda u: (
                        0 if _is_same_troop_upgrade(u) else 1,
                        0 if (u.row, u.col) in dup_hexes else 1,
                        u.star,
                        u.row if u.row is not None else 2,
                    ),
                )
            elif bu_role == "back":
                ordered_board = sorted(
                    board_units,
                    key=lambda u: (
                        0 if _is_same_troop_upgrade(u) else 1,
                        0 if (u.row, u.col) in dup_hexes else 1,
                        u.star,
                        -(u.row if u.row is not None else 1),
                    ),
                )
            else:
                # Unknown role: prefer same-troop upgrades, then duplicate hexes, then middle rows
                ordered_board = sorted(
                    board_units,
                    key=lambda u: (
                        0 if _is_same_troop_upgrade(u) else 1,
                        0 if (u.row, u.col) in dup_hexes else 1,
                        u.star,
                        abs((u.row if u.row is not None else 1) - 1),
                    ),
                )

            candidates = []
            for fu in ordered_board:
                if (fu.row, fu.col) in used_board_hexes:
                    continue
                known_f = state.board_map.get((fu.row, fu.col))
                if known_f == "trait_dummy":
                    continue
                is_dup = (fu.row, fu.col) in dup_hexes
                is_same_upgrade = bool(bu_name and known_f == bu_name and fu.star < bu.star)
                # Never inflate a 1*/2* duplicate's star to the primary 3*'s star,
                # including when a T2/T3 quest spawns a higher-star copy of the exact
                # same troop on the bench (e.g. Magic Archer 3* bench vs 2* board).
                eff_f_star = (
                    fu.star
                    if (is_dup or is_same_upgrade)
                    else (max(fu.star, state.star(known_f)) if known_f else fu.star)
                )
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
                # Aim slightly below hex centre on rows 0-2 where Merge Tactics
                # reliably accepts bench->board swap drops; keep row 3 centered
                # so drops never graze the wooden bench lip directly below row 3.
                drop_y = ty if target.row == 3 else (ty + 16)
                self._drag(bx, by + BENCH_GRAB_DY, tx, drop_y, duration_ms=DRAG_DURATION_MS)
                t_after_drag1 = time.monotonic()
                swapped_ok = False
                # Always verify & retry for 3*/4* bench carries (up to +1.0s grace) so a
                # 3* carry (e.g. Firecracker 3* in M2 R6) is NEVER abandoned on the bench!
                verify_cutoff = (deadline + 1.0) if bu.star >= 3 else (deadline - 0.5)
                if time.time() < verify_cutoff:
                    def _make_swap_settled(t_release):
                        def _swap_settled(f):
                            if f is None:
                                return "ok"
                            if self.reader.phase(f) != "deploy":
                                return "phase_ended"
                            after_u = self.reader.board_units(f)
                            if any(
                                u.row == target.row and u.col == target.col and u.star >= bu.star
                                for u in after_u
                            ):
                                return "ok"
                            # Occlusion fallback: ONLY after >= 0.32s AND with a non-empty
                            # bench scan confirming the bench slot no longer holds the same
                            # star AND the board target no longer holds the old/lower star.
                            if after_u and (time.monotonic() - t_release) >= 0.32:
                                after_bench = self.reader.bench_units_detected(f)
                                still_on_bench = any(
                                    b.slot_idx == bu.slot_idx and b.star >= bu.star
                                    for b in after_bench
                                )
                                target_still_same_or_low = any(
                                    u.row == target.row
                                    and u.col == target.col
                                    and (u.star <= target.star or u.star < bu.star)
                                    for u in after_u
                                )
                                if after_bench and not still_on_bench and not target_still_same_or_low:
                                    return "ok"
                            return False
                        return _swap_settled

                    _, settled1 = wait_for_frame(
                        self.adb,
                        _make_swap_settled(t_after_drag1),
                        timeout_s=0.65,
                        poll_s=0.05,
                        min_wait_s=0.0,
                        after_ts=t_after_drag1,
                        fallback_sleep_s=0.0,
                    )
                    if settled1 == "phase_ended":
                        return actions
                    swapped_ok = (settled1 == "ok")
                    if not swapped_ok:
                        # Retry grabbing at wooden plank center `(bx, by)` (catches
                        # short bench troops like goblin/firecracker) and drop on
                        # target hex center clamped around its live health-bar body.
                        retry_x = tx
                        if target.bar_y:
                            raw_ry = int(target.bar_y + HEALTH_BAR_TO_BODY_DY)
                            retry_y = max(ty - 20, min(ty + 10, raw_ry))
                        else:
                            retry_y = ty
                        logger.info(
                            f"[BOARD] star swap retry (slower drag to body): "
                            f"bench[{bu.slot_idx}] -> hex({target.row},{target.col}) "
                            f"({retry_x},{retry_y})"
                        )
                        self._drag(bx, by, retry_x, retry_y, duration_ms=580)
                        t_after_drag2 = time.monotonic()
                        _, settled2 = wait_for_frame(
                            self.adb,
                            _make_swap_settled(t_after_drag2),
                            timeout_s=0.70,
                            poll_s=0.05,
                            min_wait_s=0.0,
                            after_ts=t_after_drag2,
                            fallback_sleep_s=0.0,
                        )
                        if settled2 == "phase_ended":
                            return actions
                        swapped_ok = (settled2 == "ok")
                used_board_hexes.add((target.row, target.col))
                if swapped_ok:
                    used_bench_slots.add(bu.slot_idx)
                    bench_name_cache.pop(bu.slot_idx, None)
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
                            used_board_hexes.add((dr, dc))
                            state.board_map.pop((target.row, target.col), None)
                            state.board_map[(dr, dc)] = bu_name
                            actions["repositions"] += 1
                    break
                logger.warning(
                    f"[BOARD] star swap FAILED twice: bench[{bu.slot_idx}] -> "
                    f"hex({target.row},{target.col}) bar=({target.bar_x},{target.bar_y})"
                )
                rec = getattr(self, "flight_recorder", None)
                if rec is not None:
                    rec.record_anomaly_frame(
                        screen,
                        state,
                        "swap_failed",
                        f"{label_b} bench[{bu.slot_idx}]->hex({target.row},{target.col})",
                        reader=self.reader,
                    )
            if not swapped_any:
                used_bench_slots.add(bu.slot_idx)

        if actions["star_swaps"] > 0 and time.time() < deadline:
            screen = self.adb.screenshot()
            if screen is None or self.reader.phase(screen) != "deploy":
                return actions
            board_units = self.reader.board_units(screen)
            bench_units = self.reader.bench_units_detected(screen)
            occupied_hexes = self._occupied_hexes(screen, board_units)
            self._prune_board_map(state, occupied_hexes)

        # --- Step 3: P4 Surrogate multi-swap lineup optimizer (up to 3 swaps/round) ---
        # When P3 ONNX (or persistent `board_map`) knows our arena + bench and the
        # P4 neural surrogate is ready, evaluate exact C(n, k) subsets against the
        # scouted enemy (or round meta bank) in < 1 ms to execute multi-unit trait
        # pivots (e.g. clan(4) / ranger(4)) that single-swap linear scoring misses!
        surrogate_swapped = False
        if (
            state.pivoted
            and self.surrogate is not None
            and self.surrogate.ready
            and bench_units
            and len(board_units) >= 3
            and time.time() < deadline - 0.5
        ):
            surrogate_swapped = self._surrogate_multi_swap(
                screen,
                state,
                board_units,
                bench_units,
                occupied_hexes,
                used_board_hexes,
                used_bench_slots,
                bench_name_cache,
                deadline,
                actions,
                max_swaps=(4 if self._fast_1v1 else 3),
                min_dp_win=(0.035 if self._fast_1v1 else 0.025),
            )
            if surrogate_swapped and time.time() < deadline:
                screen = self.adb.screenshot()
                if screen is None or self.reader.phase(screen) != "deploy":
                    return actions
                board_units = self.reader.board_units(screen)
                bench_units = self.reader.bench_units_detected(screen)
                occupied_hexes = self._occupied_hexes(screen, board_units)
                self._prune_board_map(state, occupied_hexes)

        # --- Step 3b: Fallback single-swap smart value/synergy swap (Pivot / Round 2+) ---
        if (
            not surrogate_swapped
            and state.pivoted
            and bench_units
            and board_units
            and time.time() < deadline - 0.5
        ):
            # Score bench vs board using ONLY units actually on the board when
            # board_map has entries (prevents bench duplicates from zeroing out
            # synergy scores of a 5-cost Archer Queen 2* sitting on bench!).
            board_active = [
                nm for nm in dict.fromkeys(state.board_map.values()) if nm != "trait_dummy"
            ] or state.active_troops()
            carries = state.carry_troops()
            dup_hexes = self._duplicate_board_hexes(board_units, state.board_map)
            board_max_star = {}
            for fu in board_units:
                nm = state.board_map.get((fu.row, fu.col))
                if nm:
                    board_max_star[nm] = max(board_max_star.get(nm, 0), fu.star)
            for pos, nm in state.board_map.items():
                if pos in occupied_hexes and nm and nm != "trait_dummy":
                    board_max_star[nm] = max(board_max_star.get(nm, 0), state.star(nm))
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
                cnt_b = state.copies.get(name, 0)
                can_inf_b = name not in board_active and (bu.star >= 2 or cnt_b in (2, 4, 8))
                eff_b_star = max(bu.star, state.star(name)) if can_inf_b else bu.star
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
                            if nm != "trait_dummy"
                        ]
                        raw_rid_b = getattr(state, "ruler_id", "royale_king") or "royale_king"
                        r_id_b = "empress" if raw_rid_b == "spirit_empress" else (
                            raw_rid_b if raw_rid_b in ("royale_king", "barbarian_king", "empress") else "royale_king"
                        )
                        enc_kw = dict(
                            ruler_type=r_id_b,
                            rounds_lost=state.loss_bonuses,
                            extra_traits=getattr(state, "extra_traits", None),
                            num_equipments=len(getattr(state, "equipped_items", ()) or ()),
                            num_dummies=int(getattr(state, "num_dummies", 0)),
                            undead_kos=int(getattr(state, "undead_kos", 0)),
                        )
                        embs = [encode_team(cur_team, **enc_kw)]
                        for idx_rep in range(len(cur_team)):
                            if cur_team[idx_rep][1] <= eff_b_star:
                                alt = list(cur_team)
                                alt[idx_rep] = (name, eff_b_star)
                                embs.append(encode_team(alt, **enc_kw))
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
                cnt_bb = state.copies.get(b_name, 0)
                can_inf_bb = b_name not in board_names_known and (bu.star >= 2 or cnt_bb in (2, 4, 8))
                bu_eff_star = max(bu.star, state.star(b_name)) if can_inf_bb else bu.star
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
                    if known_pre == "trait_dummy":
                        continue
                    is_pending_pre = known_pre in state.pending_sell if known_pre else False
                    # HARD GUARD: NEVER evict a visual 3*/4* unit on the board for a
                    # lower-star bench unit (even on [DUP->BENCH] or pending_sell — a
                    # hallucinated duplicate name in board_map must NEVER bench a 3*!).
                    if fu.star >= 3 and bu_eff_star < fu.star:
                        continue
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
                # (SKIP board SIFT taps when zero-tap ONNX perception is active so we never
                # open troop info panels mid-match and obscure vision!)
                perception_active = bool(
                    getattr(getattr(self.reader, "perception", None), "enabled", False)
                )
                if not perception_active and (
                    weakest_board is None or b_pwr < weakest_board[0] + MIN_SWAP_POWER_GAIN
                ):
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
                    gx, gy = self._bench_grab_point(bu)
                    tx, ty = self._hex_drop_point(fu)
                    swap_ok, post_v = self._verified_drag(
                        gx, gy, tx, ty, pre_screen=screen, deadline=deadline
                    )
                    if post_v is not None:
                        screen = post_v
                    if not swap_ok:
                        logger.warning(
                            f"[BOARD] value swap unconfirmed for {b_name} bench[{bu.slot_idx}] "
                            f"-> hex({fu.row},{fu.col}); keeping board_map intact"
                        )
                        bench_name_cache.pop(bu.slot_idx, None)
                    else:
                        if state.copies.get(b_name, 0) <= 1:
                            for old_p in [p for p, nm in state.board_map.items() if nm == b_name and p != (fu.row, fu.col)]:
                                state.board_map.pop(old_p, None)
                        state.board_map[(fu.row, fu.col)] = b_name
                        bench_name_cache.pop(bu.slot_idx, None)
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

        # --- Step 4: Screen-truth 0-tap resync + Frontline / Mid / Backline positioning audit ---
        # Bug #6 fix: always enter Step 4 even near the budget edge (`deadline + 0.6` grace)
        # so an exposed ranged carry on row 0/1 NEVER gets stranded on the frontline!
        if state.pivoted and board_units and time.time() < deadline + 0.4:
            # Refresh `screen` & `board_units` if Step 3b mutated the board, so Step 4
            # never resyncs against a stale pre-swap frame and reverts a fresh swap!
            if actions.get("value_swaps", 0) > 0 and hasattr(self.adb, "screenshot"):
                fresh_post = self.adb.screenshot()
                if fresh_post is not None and self.reader.phase(fresh_post) == "deploy":
                    screen = fresh_post
                    fresh_bu = self.reader.board_units(screen)
                    if fresh_bu:
                        board_units = fresh_bu
                        occupied_hexes = {
                            (u.row, u.col) for u in board_units if u.row is not None
                        }
            self._resync_board_map_before_positioning(
                screen, state, skip_hexes=used_board_hexes
            )
            t_ratio_pos = (
                self.reader.deploy_time_ratio(screen)
                if hasattr(self.reader, "deploy_time_ratio")
                else None
            )
            self._optimize_positioning(
                board_units,
                occupied_hexes,
                state,
                deadline,
                actions,
                t_ratio=t_ratio_pos,
                screen=screen,
            )

        return actions

    def _resync_board_map_before_positioning(self, screen, state, skip_hexes=None):
        """Screen-truth 0-tap guard before `_optimize_positioning()`.

        Prevents stale `board_map` entries (e.g. a failed swap leaving `princess`
        at `(3, 0)` while `board_map` says `boss_bandit`) from pushing a ranged
        carry onto row 0 frontline! Uses only bar-anchored `UnitCropClassifier`
        with high confidence (`>= 0.85`).
        """
        perception = getattr(self.reader, "perception", None)
        if (
            screen is None
            or perception is None
            or not getattr(perception, "enabled", False)
        ):
            return 0
        try:
            perc = perception.perceive_own(screen, self.reader) or {}
        except Exception:
            return 0
        skip = set(skip_hexes or ())
        fixes = 0
        known_roster = set(state.copies.keys())
        for pu in perc.get("board", ()):
            if (
                getattr(pu, "source", "crop") == "yolo"
                or pu.confidence < 0.85
                or pu.row is None
                or pu.col is None
                or not pu.name
            ):
                continue
            pos = (pu.row, pu.col)
            mapped = state.board_map.get(pos)
            if mapped == "trait_dummy" or mapped == pu.name:
                continue
            # Trust high-conf crop whenever it fixes a dangerous role mismatch
            # (`back` <-> `front`/`mid` — even on `skip_hexes` so a failed swap
            # never leaves a ranged carry stranded on row 0!) or matches an owned
            # troop on an unswapped hex (`conf >= 0.85`).
            role_conflict = (
                mapped is not None
                and (
                    (troop_role(pu.name) == "back" and troop_role(mapped) in ("front", "mid"))
                    or (troop_role(pu.name) == "front" and troop_role(mapped) == "back")
                )
            )
            if pos in skip and not role_conflict:
                continue
            if role_conflict or (pu.name in known_roster and pu.confidence >= 0.85):
                logger.info(
                    f"[GROUND] pre-position resync hex{pos}: "
                    f"{mapped} -> {pu.name} (conf={pu.confidence:.2f})"
                )
                state.board_map[pos] = pu.name
                fixes += 1
        return fixes

    def _surrogate_multi_swap(
        self,
        screen,
        state,
        board_units,
        bench_units,
        occupied_hexes,
        used_board_hexes,
        used_bench_slots,
        bench_name_cache,
        deadline,
        actions,
        max_swaps=3,
        min_dp_win=0.025,
    ):
        """Evaluate global C(n, k) board+bench lineups via P4 neural surrogate and execute up to `max_swaps`.

        Returns True if >= 1 surrogate-guided swap was executed, False otherwise.
        """
        import numpy as np
        from core.combat_surrogate import encode_team

        dup_hexes = self._duplicate_board_hexes(board_units, state.board_map)

        # 1. Gather known board slots (require high coverage so surrogate sees the real team)
        board_entries = []  # (fu, name, eff_star, is_dup, is_pending, locked)
        dummy_on_board = 0
        for fu in board_units:
            if fu.row is None or fu.col is None:
                continue
            pos = (fu.row, fu.col)
            nm = state.board_map.get(pos)
            if nm == "trait_dummy":
                dummy_on_board += 1
                continue
            if not nm:
                continue
            is_dup = pos in dup_hexes
            is_pending = nm in state.pending_sell
            eff_star = fu.star if (is_dup or is_pending) else max(fu.star, state.star(nm))
            locked = (
                pos in used_board_hexes
                or (
                    not is_dup
                    and not is_pending
                    and (eff_star >= 3 or state.copies.get(nm, 0) == 3)
                )
            )
            board_entries.append((fu, nm, eff_star, is_dup, is_pending, locked))

        real_board_count = max(
            len(board_entries),
            len(board_units) - max(dummy_on_board, getattr(state, "num_dummies", 0)),
        )
        if len(board_entries) < max(3, real_board_count - 1):
            return False

        board_max_star = {}
        for _, nm, eff_star, _, _, _ in board_entries:
            board_max_star[nm] = max(board_max_star.get(nm, 0), eff_star)

        # 2. Gather known bench candidates (zero-tap cache first; up to 2 SIFT probes if needed)
        # Keep only the highest visual-star slot per troop name so a 1* 3rd copy on
        # bench never gets inflated to 2* ahead of the real 2* bench copy!
        bench_entries = []  # (bu, name, eff_star)
        seen_bench_names = set()
        probed = 0
        for bu in sorted(bench_units, key=lambda u: -u.star):
            if bu.slot_idx in used_bench_slots:
                continue
            nm = bench_name_cache.get(bu.slot_idx)
            if nm is None and probed < 2 and time.time() < deadline - 1.2:
                probed += 1
                nm = self._identify_cell(bu.x, bu.y)
                if nm is not None:
                    bench_name_cache[bu.slot_idx] = nm
                    if self.dataset_collector is not None:
                        self.dataset_collector.record_unit(
                            screen,
                            nm,
                            bu.x,
                            bu.y,
                            zone="bench",
                            match_id=state.match_id,
                            round_num=state.round_num,
                            pos_key=("bench", bu.slot_idx),
                            frame_key=f"{state.match_id}_R{state.round_num}_own",
                        )
            if nm is None or nm in state.pending_sell or nm in state.excess_sell_bench:
                continue
            if nm in seen_bench_names:
                continue
            if board_max_star.get(nm, 0) >= bu.star:
                if board_max_star.get(nm, 0) >= 3 or state.copies.get(nm, 0) >= 4:
                    state.excess_sell_bench.add(nm)
                continue
            eff_b_star = max(bu.star, state.star(nm)) if nm not in board_max_star else bu.star
            seen_bench_names.add(nm)
            bench_entries.append((bu, nm, eff_b_star))

        if not bench_entries:
            return False

        # 3. Build opponent embedding from 0-tap scouted enemy units when coverage is high
        #    (avoid evaluating a 6-unit team against a 2-unit partial enemy snapshot!)
        opp_emb = None
        scout_intel = state.scout_intel or {}
        enemy_units = scout_intel.get("enemy_units") or []
        enemy_count = int(scout_intel.get("enemy_count") or len(enemy_units))
        if len(enemy_units) >= max(2, int(enemy_count * 0.6)):
            opp_field = [(e["name"], int(e.get("star", 1))) for e in enemy_units if e.get("name")]
            if len(opp_field) >= max(2, int(enemy_count * 0.6)):
                opp_emb = encode_team(opp_field)

        locked_board = [e for e in board_entries if e[5]]
        flex_board = [e for e in board_entries if not e[5]]
        if not flex_board:
            return False

        # Current baseline team
        cur_team = [(nm, st) for _, nm, st, _, _, _ in board_entries]
        cur_dup_count = len(cur_team) - len({nm for nm, _ in cur_team})
        k_flex = len(flex_board)
        # Pool of flexible slots: indices 0..k_flex-1 are flex_board, k_flex.. are bench_entries
        pool_items = [("board", i, flex_board[i][1], flex_board[i][2]) for i in range(k_flex)] + [
            ("bench", j, bench_entries[j][1], bench_entries[j][2]) for j in range(len(bench_entries))
        ]
        locked_names = {nm for _, nm, _, _, _, _ in locked_board}

        # Enumerate valid subsets within <= max_swaps from current flex_board
        valid_subsets = []  # (out_board_idxs, in_bench_idxs, team_list, evicts_bad)
        bad_board_idxs = {i for i, e in enumerate(flex_board) if e[3] or e[4]}

        use_exact = math.comb(len(pool_items), k_flex) <= 84
        if use_exact:
            for comb in combinations(range(len(pool_items)), k_flex):
                chosen_set = set(comb)
                out_idxs = [i for i in range(k_flex) if i not in chosen_set]
                in_idxs = [idx - k_flex for idx in comb if idx >= k_flex]
                if not in_idxs or len(in_idxs) > max_swaps:
                    continue
                kept_board_items = [pool_items[idx] for idx in comb if idx < k_flex]
                in_bench_items = [pool_items[idx] for idx in comb if idx >= k_flex]
                kept_names = set(locked_names) | {nm for _, _, nm, _ in kept_board_items}
                in_names = [nm for _, _, nm, _ in in_bench_items]
                # Never bring in a duplicate of any kept/locked/incoming unit
                if len(set(in_names)) != len(in_names) or any(nm in kept_names for nm in in_names):
                    continue
                cand_team = (
                    [(nm, st) for _, nm, st, _, _, _ in locked_board]
                    + [(nm, st) for _, _, nm, st in kept_board_items]
                    + [(nm, st) for _, _, nm, st in in_bench_items]
                )
                new_dup_count = len(cand_team) - len({nm for nm, _ in cand_team})
                if new_dup_count > 0 and new_dup_count >= cur_dup_count:
                    continue
                evicts_bad = any(i in bad_board_idxs for i in out_idxs)
                valid_subsets.append((out_idxs, in_idxs, cand_team, evicts_bad))
        else:
            # 1-swap and 2-swap combinations when pool is very large
            for r in range(1, min(max_swaps, k_flex, len(bench_entries)) + 1):
                if r > 2:
                    break
                for out_comb in combinations(range(k_flex), r):
                    out_set = set(out_comb)
                    kept = [flex_board[i] for i in range(k_flex) if i not in out_set]
                    kept_names = set(locked_names) | {e[1] for e in kept}
                    for in_comb in combinations(range(len(bench_entries)), r):
                        in_names = [bench_entries[j][1] for j in in_comb]
                        if len(set(in_names)) != r or any(nm in kept_names for nm in in_names):
                            continue
                        cand_team = (
                            [(nm, st) for _, nm, st, _, _, _ in locked_board]
                            + [(e[1], e[2]) for e in kept]
                            + [(bench_entries[j][1], bench_entries[j][2]) for j in in_comb]
                        )
                        new_dup_count = len(cand_team) - len({nm for nm, _ in cand_team})
                        if new_dup_count > 0 and new_dup_count >= cur_dup_count:
                            continue
                        evicts_bad = any(i in bad_board_idxs for i in out_comb)
                        valid_subsets.append((list(out_comb), list(in_comb), cand_team, evicts_bad))

        if not valid_subsets:
            return False

        try:
            num_dummies = int(getattr(state, "num_dummies", 0))
            ex_traits = getattr(state, "extra_traits", None)
            num_eq = len(getattr(state, "equipped_items", ()) or ())
            undead_kos = int(getattr(state, "undead_kos", 0))
            raw_rid = getattr(state, "ruler_id", "royale_king") or "royale_king"
            r_id = "empress" if raw_rid == "spirit_empress" else (
                raw_rid if raw_rid in ("royale_king", "barbarian_king", "empress") else "royale_king"
            )
            embs = [
                encode_team(
                    cur_team,
                    ruler_type=r_id,
                    rounds_lost=state.loss_bonuses,
                    extra_traits=ex_traits,
                    num_equipments=num_eq,
                    num_dummies=num_dummies,
                    undead_kos=undead_kos,
                )
            ] + [
                encode_team(
                    t,
                    ruler_type=r_id,
                    rounds_lost=state.loss_bonuses,
                    extra_traits=ex_traits,
                    num_equipments=num_eq,
                    num_dummies=num_dummies,
                    undead_kos=undead_kos,
                )
                for _, _, t, _ in valid_subsets
            ]
            p_arr, m_arr = self.surrogate.evaluate_boards_vs_meta(
                np.stack(embs, axis=0), round_num=state.round_num, opp_emb=opp_emb
            )
        except Exception as e:
            logger.debug(f"[BOARD] surrogate multi-swap skipped: {e}")
            return False

        def _active_syn_tiers(team_pairs):
            distinct = list(dict.fromkeys(nm for nm, _ in team_pairs if nm != "trait_dummy"))
            return {
                trait: sum(1 for th in THRESHOLDS if cnt >= th)
                for trait, cnt in trait_counts(distinct).items()
            }

        base_p = float(p_arr[0])
        base_score = base_p + 0.03 * float(m_arr[0])
        cur_stars = sum(st for _, st in cur_team)
        cur_tiers = _active_syn_tiers(cur_team)
        cur_syns = sum(cur_tiers.values())
        best_idx = None
        best_score = base_score
        best_dp = 0.0
        for k, (out_idxs, in_idxs, cand_team, evicts_bad) in enumerate(valid_subsets):
            p_k = float(p_arr[k + 1])
            sc_k = p_k + 0.03 * float(m_arr[k + 1])
            dp_k = p_k - base_p
            cand_stars = sum(st for _, st in cand_team)
            cand_tiers = _active_syn_tiers(cand_team)
            cand_syns = sum(cand_tiers.values())
            breaks_active_tier = any(
                cand_tiers.get(tr, 0) < lvl for tr, lvl in cur_tiers.items() if lvl > 0
            )
            # Reward real star upgrades and newly unlocked synergy thresholds even when
            # the surrogate win-prob delta is modest (+0.4%+), matching human 1v1 swaps!
            # Never break an active synergy threshold (e.g. ranger(4) -> 3) for < +5%!
            has_structural_gain = (cand_stars > cur_stars) or (cand_syns > cur_syns)
            req_dp = 0.0 if evicts_bad else (0.004 if has_structural_gain else min_dp_win)
            if breaks_active_tier and not evicts_bad:
                req_dp = max(req_dp, 0.05)
            # Slight per-swap penalty (0.004) prefers fewer drags when EV ties
            eff_sc = sc_k - 0.004 * (len(in_idxs) - 1)
            if dp_k >= req_dp and eff_sc > best_score:
                best_score = eff_sc
                best_idx = k
                best_dp = dp_k

        if best_idx is None:
            return False

        out_idxs, in_idxs, _, _ = valid_subsets[best_idx]
        # Role-match incoming bench units to outgoing board hexes:
        # back -> highest row (row 3/2), front -> lowest row (row 0/1)
        out_objs = [flex_board[i] for i in out_idxs]
        in_objs = [bench_entries[j] for j in in_idxs]
        role_order = {"front": 0, "mid": 1, "back": 2}
        in_objs.sort(key=lambda x: (role_order.get(troop_role(x[1]), 1), -x[2]))
        out_objs.sort(key=lambda x: (x[0].row if x[0].row is not None else 1, x[2]))

        swaps_done = 0
        cur_ms_screen = screen
        for (bu, b_name, b_star), (fu, f_name, f_star, is_dup, is_pending, _) in zip(in_objs, out_objs):
            if time.time() >= deadline - 0.3:
                break
            dup_tag = " [DUP->BENCH]" if is_dup else (" [SELL->BENCH]" if is_pending else "")
            logger.info(
                f"[BOARD] P4 surrogate multi-swap ({swaps_done + 1}/{len(in_objs)}, "
                f"dp={best_dp:+.1%}){dup_tag}: {b_name} ({b_star}*) bench[{bu.slot_idx}] "
                f"-> replaced {f_name} ({f_star}*) at hex({fu.row},{fu.col})"
            )
            gx, gy = self._bench_grab_point(bu)
            tx, ty = self._hex_drop_point(fu)
            is_last_swap = (swaps_done + 1 == len(in_objs))
            swap_ok = True
            if (
                is_last_swap
                and self.async_runner is not None
                and not (troop_role(b_name) == "back" and fu.row is not None and fu.row <= 1)
            ):
                # Overlap PlacementSolver computation with the final verified drag animation!
                post_map = dict(state.board_map)
                post_map[(fu.row, fu.col)] = b_name
                post_stars = {nm: state.star(nm) for nm in post_map.values()}
                post_intel = state.scout_intel
                cache_key = tuple(sorted(post_map.items()))
                (swap_ok, post_ms), pref_plan = self.async_runner.run_overlapped(
                    lambda gx=gx, gy=gy, tx=tx, ty=ty, ps=cur_ms_screen: self._verified_drag(
                        gx, gy, tx, ty, pre_screen=ps, deadline=deadline
                    ),
                    lambda: solve_placement_sim(
                        list(post_map.values()),
                        stars=post_stars,
                        scout_intel=post_intel,
                        current_map=post_map,
                        max_moves=MAX_REPOSITIONS_PER_ROUND,
                    ),
                )
                if post_ms is not None:
                    cur_ms_screen = post_ms
                if swap_ok:
                    self._prefetched_placement = (cache_key, pref_plan)
            else:
                swap_ok, post_ms = self._verified_drag(
                    gx, gy, tx, ty, pre_screen=cur_ms_screen, deadline=deadline
                )
                if post_ms is not None:
                    cur_ms_screen = post_ms
            if not swap_ok:
                logger.warning(
                    f"[BOARD] surrogate multi-swap unconfirmed for {b_name} bench[{bu.slot_idx}] "
                    f"-> hex({fu.row},{fu.col}); skipping map mutation"
                )
                bench_name_cache.pop(bu.slot_idx, None)
                continue
            state.board_map[(fu.row, fu.col)] = b_name
            used_board_hexes.add((fu.row, fu.col))
            used_bench_slots.add(bu.slot_idx)
            bench_name_cache.pop(bu.slot_idx, None)
            actions["value_swaps"] += 1
            swaps_done += 1

            if is_dup:
                primary_star = dup_hexes.get((fu.row, fu.col), 0)
                if primary_star >= 3 or state.copies.get(f_name, 0) >= 4:
                    state.excess_sell_bench.add(f_name)
            elif f_star == 1 and not state.is_protected(f_name):
                state.pending_sell.add(f_name)

            # Immediate safety pull-back if a ranged carry landed on row 0-1
            if troop_role(b_name) == "back" and fu.row is not None and fu.row <= 1 and time.time() < deadline - 0.4:
                safe_dest = self._best_empty_hex("back", occupied_hexes, scout_intel=state.scout_intel)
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
                    used_board_hexes.add((dr, dc))
                    state.board_map.pop((fu.row, fu.col), None)
                    state.board_map[(dr, dc)] = b_name
                    self._prefetched_placement = None
                    actions["repositions"] += 1

        return swaps_done > 0

    def _optimize_positioning(
        self, board_units, occupied_hexes, state, deadline, actions, t_ratio=None, screen=None
    ):
        """Ensure tanks hold row 0, melee DPS hold row 1, and ranged sit in row 3 corners.

        Uses `state.board_map` first (0 taps!) and probes up to 2 unknown units
        standing on row 0 (frontline) or row 3 (backline) when budget allows and
        zero-tap ONNX perception is disabled.
        """
        unit_by_hex = {(u.row, u.col): u for u in board_units if u.row is not None}
        perception_active = bool(
            getattr(getattr(self.reader, "perception", None), "enabled", False)
        )
        allow_cosmetic = t_ratio is None or t_ratio >= 0.06

        # Probe up to 3 unknown units on exposed rows ONLY when zero-tap ONNX
        # perception is disabled (or an unmapped Trait Dummy is active, since
        # dummies have no troop portrait and must be tagged once for tanking).
        num_dummies = getattr(state, "num_dummies", 0)
        mapped_dummies = sum(1 for nm in state.board_map.values() if nm == "trait_dummy")
        if not perception_active or num_dummies > mapped_dummies:
            probed = 0
            probe_rows = (0, 1, 2, 3) if num_dummies > mapped_dummies else (0, 3)
            probe_order = sorted(
                [
                    u
                    for u in board_units
                    if (u.row, u.col) not in state.board_map
                    and (not perception_active or u.star == 1)
                ],
                key=lambda u: (0 if u.row == 0 else (1 if u.row == 3 else 2), u.col),
            )
            for fu in probe_order:
                if probed >= 3 or time.time() >= deadline - 0.6:
                    break
                if fu.row not in probe_rows:
                    continue
                probed += 1
                name = self._identify_cell(fu.x, fu.y)
                if name is not None:
                    state.board_map[(fu.row, fu.col)] = name
                elif num_dummies > mapped_dummies and fu.star == 1:
                    # Confirm we are still in deploy phase so a battle-transition miss
                    # never mis-tags a real 1* troop as a trait_dummy!
                    still_deploy = True
                    if hasattr(self.adb, "screenshot"):
                        chk = self.adb.screenshot()
                        if chk is not None and self.reader.phase(chk) != "deploy":
                            still_deploy = False
                    if still_deploy:
                        # Trait Dummies have a 1* health bar with no troop card portrait:
                        # tag as `trait_dummy` (role='front') so Priority 3 tanks it on row 0
                        # and Step 2/3 swaps strictly skip it!
                        state.board_map[(fu.row, fu.col)] = "trait_dummy"
                        mapped_dummies += 1
                        logger.info(
                            f"[BOARD] detected trait_dummy at hex({fu.row},{fu.col}) -> frontline tank"
                        )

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
        cur_pos_screen = screen
        # Safety grace (+0.8s) strictly for pulling exposed ranged carries off row 0/1!
        ranged_deadline = deadline + 0.8

        # Priority 1: Direct 1-swipe verified swap between an exposed ranged unit & a backline tank!
        # Bug #6 fix: grab from torso (`_hex_grab_point`, avoiding row-3 bench lip) and verify
        # via `_verified_drag` so a failed swap NEVER silently corrupts `state.board_map`!
        while (
            exposed_ranged
            and backline_tanks
            and moves_done < MAX_REPOSITIONS_PER_ROUND
            and time.time() < ranged_deadline
        ):
            rr, rc, r_name = exposed_ranged.pop(0)
            tr, tc, t_name = backline_tanks.pop(0)
            rx, ry = PLAYER_HEX_ROWS[rr][rc]
            tx, ty = self._hex_grab_point(tr, tc)
            logger.info(
                f"[BOARD] role swap: tank {t_name} ({tr},{tc}) <-> ranged {r_name} ({rr},{rc})"
            )
            moved_ok, post_p = self._verified_drag(
                tx, ty, rx, ry, pre_screen=cur_pos_screen, retry_on_fail=True, deadline=ranged_deadline
            )
            if post_p is not None:
                cur_pos_screen = post_p
            if not moved_ok:
                logger.warning(
                    f"[BOARD] role swap unconfirmed: {t_name} ({tr},{tc}) <-> {r_name} ({rr},{rc}); keeping board_map"
                )
                # Put ranged unit back so Priority 2 can still pull it to an empty backline hex!
                exposed_ranged.insert(0, (rr, rc, r_name))
                continue
            state.board_map[(rr, rc)] = t_name
            state.board_map[(tr, tc)] = r_name
            if rr == 0:
                front_tanks_count += 1
            moves_done += 1
            actions["repositions"] += 1

        # Priority 2: Move remaining exposed ranged carries into safe row 3 corners
        # (or swap with a backline mid unit if no empty back hex exists)
        for rr, rc, r_name in exposed_ranged:
            if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= ranged_deadline:
                break
            dest = self._best_empty_hex("back", occupied_hexes, scout_intel=state.scout_intel)
            if dest is not None and dest[0] > rr:
                dr, dc, dx, dy = dest
                rx, ry = self._hex_grab_point(rr, rc)
                logger.info(
                    f"[BOARD] repositioned ranged {r_name} ({rr},{rc}) -> back corner ({dr},{dc})"
                )
                moved_ok, post_p = self._verified_drag(
                    rx, ry, dx, dy, pre_screen=cur_pos_screen, retry_on_fail=True, deadline=ranged_deadline
                )
                if post_p is not None:
                    cur_pos_screen = post_p
                if not moved_ok:
                    logger.warning(
                        f"[BOARD] ranged pull-back unconfirmed: {r_name} ({rr},{rc}) -> ({dr},{dc}); keeping board_map"
                    )
                    continue
                occupied_hexes.discard((rr, rc))
                occupied_hexes.add((dr, dc))
                state.board_map.pop((rr, rc), None)
                state.board_map[(dr, dc)] = r_name
                moves_done += 1
                actions["repositions"] += 1
            elif backline_mids:
                mr, mc, m_name = backline_mids.pop(0)
                rx, ry = PLAYER_HEX_ROWS[rr][rc]
                mx, my = self._hex_grab_point(mr, mc)
                logger.info(
                    f"[BOARD] role swap: mid {m_name} ({mr},{mc}) <-> ranged {r_name} ({rr},{rc})"
                )
                moved_ok, post_p = self._verified_drag(
                    mx, my, rx, ry, pre_screen=cur_pos_screen, retry_on_fail=True, deadline=ranged_deadline
                )
                if post_p is not None:
                    cur_pos_screen = post_p
                if not moved_ok:
                    logger.warning(
                        f"[BOARD] mid-ranged role swap unconfirmed: {m_name} ({mr},{mc}) <-> {r_name} ({rr},{rc}); keeping board_map"
                    )
                    continue
                state.board_map[(rr, rc)] = m_name
                state.board_map[(mr, mc)] = r_name
                moves_done += 1
                actions["repositions"] += 1

        # Priority 2b: Counter-position a backline carry sitting on the enemy's
        # heavy side -> dodge to the opposite empty backline corner!
        heavy = (state.scout_intel or {}).get("heavy_side")
        if (
            allow_cosmetic
            and heavy in ("left", "right")
            and moves_done < MAX_REPOSITIONS_PER_ROUND
            and time.time() < deadline
        ):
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
        # Lot 2 (ReTaik 05:00): keep `trait_dummy` in row 3 corner when enemy fields Princess (bait!)
        enemy_has_princess = any(
            isinstance(u, dict) and u.get("name") == "princess"
            for u in ((state.scout_intel or {}).get("enemy_units") or ())
        )
        for tr, tc, t_name in backline_tanks:
            if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= deadline:
                break
            if t_name == "trait_dummy" and enemy_has_princess and tr == 3 and tc in (0, 4):
                continue
            dest = self._best_empty_hex("front", occupied_hexes, scout_intel=state.scout_intel)
            if dest is None or dest[0] >= tr:
                continue
            dr, dc, dx, dy = dest
            tx, ty = self._hex_grab_point(tr, tc)
            logger.info(
                f"[BOARD] repositioned tank {t_name} ({tr},{tc}) -> frontline ({dr},{dc})"
            )
            dur_t = 540 if t_name == "trait_dummy" else DRAG_DURATION_MS
            moved_ok, post_p = self._verified_drag(
                tx, ty, dx, dy, pre_screen=cur_pos_screen, duration_ms=dur_t, retry_on_fail=True, deadline=deadline
            )
            if post_p is not None:
                cur_pos_screen = post_p
            if not moved_ok:
                logger.warning(
                    f"[BOARD] tank push unconfirmed: {t_name} ({tr},{tc}) -> ({dr},{dc}); keeping board_map"
                )
                continue
            occupied_hexes.discard((tr, tc))
            occupied_hexes.add((dr, dc))
            state.board_map.pop((tr, tc), None)
            state.board_map[(dr, dc)] = t_name
            if dr == 0:
                front_tanks_count += 1
            moves_done += 1
            actions["repositions"] += 1

        # Priority 4: Tuck soft melee DPS (Mini PEKKA/Bandit) behind row 0 tanks onto row 1
        if allow_cosmetic and front_tanks_count >= 2:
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
            allow_cosmetic
            and len(mapped_board) >= 2
            and moves_done < MAX_REPOSITIONS_PER_ROUND
            and time.time() < deadline
        ):
            stars = {name: state.star(name) for name in mapped_board.values()}
            pref_key = tuple(sorted(mapped_board.items()))
            if (
                moves_done == 0
                and self._prefetched_placement is not None
                and self._prefetched_placement[0] == pref_key
            ):
                plan = self._prefetched_placement[1]
            elif getattr(state, "_alive_count", None) == 2 and (state.scout_intel or {}).get("enemy_units"):
                plan = solve_placement_nash_1v1(
                    list(mapped_board.values()),
                    stars=stars,
                    scout_intel=state.scout_intel,
                    current_map=mapped_board,
                    max_moves=MAX_REPOSITIONS_PER_ROUND - moves_done,
                    our_extra_traits=getattr(state, "extra_traits", None),
                    our_ruler=getattr(state, "ruler_id", "royale_king") or "royale_king",
                    our_rounds_lost=int(getattr(state, "loss_bonuses", 0)),
                    match_modifier=str(getattr(state, "modifier", None) or "none"),
                    lobby_hps=getattr(state, "_all_hps", None),
                    self_idx=int(getattr(state, "_self_slot", 0)),
                    round_num=int(state.round_num),
                    rng_seed=int(state.round_num) * 31 + len(mapped_board),
                )
            else:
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
            min_gain = (
                0.75
                if str(plan.get("mode", "")).startswith("nash_1v1")
                else (1.0 if plan.get("mode") == "micro_sim_2d" else 6.0)
            )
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
                    sx, sy = self._hex_grab_point(sr, sc)
                    dx, dy = PLAYER_HEX_ROWS[dr][dc]
                    dst_name = state.board_map.get((dr, dc))
                    logger.info(
                        f"[BOARD] solver {plan['strategy']} (+{gain:.1f}): "
                        f"{src_name} ({sr},{sc}) <-> {dst_name or 'empty'} ({dr},{dc})"
                    )
                    pre_pos_scr = (
                        self.adb.screenshot()
                        if (is_fast_transport(self.adb) and hasattr(self.adb, "screenshot"))
                        else None
                    )
                    moved_ok, _ = self._verified_drag(
                        sx,
                        sy,
                        dx,
                        dy,
                        pre_screen=pre_pos_scr,
                        retry_on_fail=False,
                        deadline=deadline,
                    )
                    if not moved_ok:
                        logger.info(
                            f"[BOARD] solver move unconfirmed for {src_name} ({sr},{sc}) -> ({dr},{dc}); keeping board_map"
                        )
                        continue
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

        # Priority 6 (Lot 3 — MT_LAST_LOOK): focused pre-combat formation search via
        # FastFight Rust v2 (`< 50 ms`), respecting `manual_locked_hexes` & human rows.
        if (
            allow_cosmetic
            and last_look_enabled()
            and len(mapped_board) >= 2
            and moves_done < MAX_REPOSITIONS_PER_ROUND
            and time.time() < deadline - 0.35
            and (state.scout_intel or {}).get("enemy_units")
        ):
            from sim.fastfight_bridge import get_default_engine

            eng = get_default_engine()
            if getattr(eng, "backend", "python") == "rust":
                t_ll = time.monotonic()
                our_units_ll = [
                    {"name": nm, "star": state.star(nm), "row": pos[0], "col": pos[1]}
                    for pos, nm in sorted(mapped_board.items())
                ]
                our_spec_ll = {
                    "units": our_units_ll,
                    "items": [
                        [it[0], it[1]] if isinstance(it, (list, tuple)) and len(it) >= 2 else it
                        for it in (getattr(state, "equipped_items", ()) or ())
                    ],
                    "extra_traits": dict(getattr(state, "extra_traits", {}) or {}),
                    "ruler": str(getattr(state, "ruler_id", "royale_king") or "royale_king"),
                    "rounds_lost": int(getattr(state, "loss_bonuses", 0)),
                    "num_dummies": int(getattr(state, "num_dummies", 0)),
                }
                opp_units_ll = [
                    {
                        "name": str(u.get("name") or "knight"),
                        "star": max(1, min(4, int(u.get("star") or 1))),
                        "row": int(u.get("row", 0)),
                        "col": int(u.get("col", 2)),
                    }
                    for u in (state.scout_intel or {}).get("enemy_units", ())
                    if isinstance(u, dict)
                ]
                if opp_units_ll:
                    opp_spec_ll = {"units": opp_units_ll}
                    locked_ll = getattr(state, "manual_locked_hexes", None) or ()
                    rem_moves = min(1, MAX_REPOSITIONS_PER_ROUND - moves_done)
                    opt_spec = last_look_optimize(
                        our_spec_ll,
                        opp_spec_ll,
                        match_modifier=str(getattr(state, "modifier", None) or "none"),
                        seed=int(state.round_num) * 97 + len(our_units_ll) * 13 + 7717,
                        locked_hexes=locked_ll,
                        enforce_human_rows=True,
                        max_moves=rem_moves,
                        quick_seeds=3,
                        verify_seeds=6,
                    )
                    new_layout_ll = {
                        (int(u["row"]), int(u["col"])): u["name"]
                        for u in (opt_spec.get("units") or ())
                        if u.get("row") is not None and u.get("col") is not None
                    }
                    ll_swaps = _extract_minimal_swaps(mapped_board, new_layout_ll, max_moves=rem_moves)
                    ll_ms = (time.monotonic() - t_ll) * 1000.0
                    for (sr, sc), (dr, dc) in ll_swaps:
                        if moves_done >= MAX_REPOSITIONS_PER_ROUND or time.time() >= deadline:
                            break
                        if (sr, sc) in locked_ll or (dr, dc) in locked_ll:
                            continue
                        if (dr, dc) in occupied_hexes and (dr, dc) not in mapped_board:
                            continue
                        src_name = state.board_map.get((sr, sc))
                        if not src_name:
                            continue
                        sx, sy = PLAYER_HEX_ROWS[sr][sc]
                        dx, dy = PLAYER_HEX_ROWS[dr][dc]
                        dst_name = state.board_map.get((dr, dc))
                        logger.info(
                            f"[BOARD] last-look ({ll_ms:.1f}ms, rust): "
                            f"{src_name} ({sr},{sc}) <-> {dst_name or 'empty'} ({dr},{dc})"
                        )
                        pre_ll_scr = (
                            self.adb.screenshot()
                            if (is_fast_transport(self.adb) and hasattr(self.adb, "screenshot"))
                            else None
                        )
                        moved_ok, _ = self._verified_drag(
                            sx,
                            sy,
                            dx,
                            dy,
                            pre_screen=pre_ll_scr,
                            retry_on_fail=False,
                            deadline=deadline,
                        )
                        if not moved_ok:
                            continue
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

    def equip_pending_items(self, screen, state, max_items=3):
        """Drag pending quest Equipment / Trait Emblems from the item tray onto optimal board troops.

        Verifies each drag via item-tray core pixel delta (calibrated SNR ~57 vs ~1-3).
        If the board is currently empty (e.g. R1 open-fort), defers cleanly without
        consuming retry attempts until troops are deployed.
        """
        pending = getattr(state, "pending_items", None)
        if not pending or screen is None:
            return 0
        if self.reader.phase(screen) != "deploy":
            return 0

        board_units = self.reader.board_units(screen)
        if not board_units:
            logger.info(
                f"[ITEM] board empty, deferring {len(pending)} pending item(s): {list(pending)}"
            )
            return 0

        equipped_now = 0
        equipped_positions = set()
        cur_screen = screen
        attempts_map = getattr(state, "item_equip_attempts", None)
        if attempts_map is None:
            attempts_map = {}
            state.item_equip_attempts = attempts_map
        equipped_log = getattr(state, "equipped_items", None)
        if equipped_log is None:
            equipped_log = []
            state.equipped_items = equipped_log

        while pending and equipped_now < max_items:
            item_id = pending[0]
            # For melee/tank items in early rounds (R2-R3), defer 1 pass if NO front/mid
            # troop is on the board yet while we already own a front/mid on the bench
            # (prevents wasting Valkyrie's Axe on a backline Musketeer in M2 R2!).
            if (
                item_id in (_MELEE_EQUIP_IDS | _TANK_EQUIP_IDS)
                and state.round_num <= 3
                and attempts_map.get(item_id, 0) == 0
            ):
                board_roles = {
                    troop_role(state.board_map[(u.row, u.col)])
                    if (u.row, u.col) in state.board_map
                    else ("front" if (u.row is not None and u.row <= 1) else "back")
                    for u in board_units
                    if state.board_map.get((u.row, u.col)) != "trait_dummy"
                }
                roster_has_front = any(
                    troop_role(nm) in ("front", "mid")
                    for nm in state.copies
                    if nm not in state.pending_sell
                )
                if not (board_roles & {"front", "mid"}) and roster_has_front:
                    attempts_map[item_id] = 1
                    logger.info(
                        f"[ITEM] deferring melee/tank item {item_id} in R{state.round_num}: "
                        f"no front/mid on board yet (frontliner waiting on bench)"
                    )
                    break

            target = choose_item_bearer(
                item_id, board_units, state, already_equipped_positions=equipped_positions
            )
            if target is None:
                logger.info(f"[ITEM] no valid non-dummy target on board for {item_id}; deferring")
                break

            pos = (target.row, target.col) if (target.row is not None and target.col is not None) else None
            target_name = state.board_map.get(pos) if pos is not None else None

            # Bug #9 fix: verify an item is actually sitting in the floating tray
            # before dragging! Prevents wasting 3 drags on an empty wooden plank when
            # selling a mislabelled bench troop falsely re-queued an already-equipped item.
            if not _item_tray_has_item(cur_screen):
                if attempts_map.get(item_id, 0) == 0 and hasattr(self.adb, "screenshot"):
                    fresh_tray = self.adb.screenshot()
                    if fresh_tray is not None and self.reader.phase(fresh_tray) == "deploy":
                        cur_screen = fresh_tray
                if not _item_tray_has_item(cur_screen):
                    pending.pop(0)
                    attempts_map.pop(item_id, None)
                    logger.info(
                        f"[ITEM] item tray visually empty for {item_id}; "
                        f"clearing phantom/already-equipped queue entry"
                    )
                    continue

            # Refine target bearer identity via 0-tap ONNX crop when available so
            # `state.equipped_items` tracks the true physical bearer (prevents false
            # re-queue when an unrelated unit is later sold!).
            perception = getattr(self.reader, "perception", None)
            if (
                pos is not None
                and perception is not None
                and getattr(perception, "enabled", False)
            ):
                try:
                    perc_eq = perception.perceive_own(cur_screen, self.reader) or {}
                    for pu in perc_eq.get("board", ()):
                        if (
                            getattr(pu, "source", "crop") != "yolo"
                            and (pu.row, pu.col) == pos
                            and pu.confidence >= 0.85
                            and pu.name
                        ):
                            target_name = pu.name
                            state.board_map[pos] = pu.name
                            break
                except Exception:
                    pass

            tx, ty = self._hex_drop_point(target)
            before_patch = _tray_core_patch(cur_screen)

            def _try_drag(src_pt, dst_pt):
                t0 = time.monotonic()
                self._drag(src_pt[0], src_pt[1], dst_pt[0], dst_pt[1], duration_ms=DRAG_DURATION_MS)
                if before_patch is None:
                    return cur_screen, None
                after_shot, matched = wait_for_frame(
                    self.adb,
                    lambda f: (
                        f is not None
                        and (_tray_core_diff(before_patch, f) or 0.0) >= ITEM_EQUIP_DIFF_MIN
                    ),
                    timeout_s=0.60,
                    poll_s=0.06,
                    min_wait_s=0.16,
                    after_ts=t0,
                    fallback_sleep_s=0.30,
                )
                if after_shot is None:
                    after_shot = self.adb.screenshot()
                diff_val = _tray_core_diff(before_patch, after_shot)
                return after_shot, diff_val

            after_shot, diff_val = _try_drag(ITEM_TRAY_CENTER, (tx, ty))
            verified = (diff_val is None) or (diff_val >= ITEM_EQUIP_DIFF_MIN)

            if not verified:
                # Retry once with slightly nudged grab + torso target
                after_shot, diff_val = _try_drag(ITEM_TRAY_RETRY_CENTER, (tx, max(0, ty - 15)))
                verified = (diff_val is None) or (diff_val >= ITEM_EQUIP_DIFF_MIN)

            if verified:
                pending.pop(0)
                attempts_map.pop(item_id, None)
                equipped_log.append((item_id, target_name or f"hex{pos}"))
                if pos is not None:
                    equipped_positions.add(pos)
                equipped_now += 1
                state.total_board_moves += 1
                diff_str = f"{diff_val:.1f}" if diff_val is not None else "n/a"
                logger.info(
                    f"[ITEM] equipped {item_id} -> {target_name or 'unit'} {pos} "
                    f"({ITEM_TRAY_CENTER} -> {(tx, ty)}, diff={diff_str})"
                )
                rec = getattr(self, "flight_recorder", None)
                if rec is not None:
                    rec.record_anomaly_frame(
                        after_shot if after_shot is not None else cur_screen,
                        state,
                        "item_equipped",
                        f"{item_id}->{target_name or 'unit'} {pos} (diff={diff_str})",
                        reader=self.reader,
                        extra={"item_id": item_id, "bearer": target_name or ""},
                    )
                if after_shot is not None:
                    cur_screen = after_shot
                    if self.reader.phase(cur_screen) != "deploy":
                        break
                    board_units = self.reader.board_units(cur_screen) or board_units
            else:
                attempts = attempts_map.get(item_id, 0) + 1
                attempts_map[item_id] = attempts
                diff_str = f"{diff_val:.1f}" if diff_val is not None else "n/a"
                if attempts >= 3:
                    pending.pop(0)
                    logger.warning(
                        f"[ITEM] giving up on {item_id} after {attempts} unverified drags "
                        f"(last diff={diff_str} < {ITEM_EQUIP_DIFF_MIN})"
                    )
                else:
                    logger.warning(
                        f"[ITEM] drag for {item_id} unverified (diff={diff_str}, attempt {attempts}/3); "
                        f"will retry next pass"
                    )
                    break

        return equipped_now
