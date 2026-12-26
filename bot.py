"""
Headless Merge Tactics bot.

Run it on the game lobby: it presses "Batalla" to search for a match, plays every
round (buys and merges toward the season target comp) and rematches on the
results screen, forever. No GUI.

    python bot.py                 # search for a match and play non-stop
    python bot.py --no-search     # already in a match: just play it
    python bot.py --duration 1800 # stop after 30 minutes
"""

import argparse
import os
import time

import cv2

from core.adb_controller import ADBController
from core.async_runner import AsyncDecisionRunner
from core.scrcpy_controller import ScrcpyController
from core.image_processing import ImageProcessor
from core.dataset_collector import AutoDatasetCollector
from core.flight_recorder import FlightRecorder
from core.game_logic import DEFAULT_PLANNER_MODE, PLANNER_MODES, GameLogic
from core.ui_wait import is_fast_transport, wait_for_frame
from core.watchdog import BotWatchdog
from config.paths import ADB_PATH
from config.board_layout import (
    ELIXIR_RECT,
    END_BUTTONS,
    END_BUTTON_THRESHOLD,
    ORB_DEDUP_RADIUS,
    ORB_FLIGHT_COOLDOWN,
    ORB_FLIGHT_CORRIDOR_PX,
    SEARCH_BUTTON,
    SEARCH_THRESHOLD,
    BENCH_CELLS,
    ORB_TAP_COOLDOWN,
    PANEL_CLOSE_TAP,
    REWARD_ICON_RECTS,
    REWARD_OPTION_CENTERS,
    RETRY_CONNECTION_BUTTON,
    RETRY_CONNECTION_RECT,
    RETRY_CONNECTION_THRESHOLD,
    SELL_BUTTON,
    SELL_THRESHOLD,
    UNKNOWN_REWARD_DIR,
)
from config.constants import ERROR_DELAY
from config.modifiers import get_modifier
from config.quest_rewards import choose_ids
from core.board_manager import is_equippable_reward
from config.rulers import DEFAULT_RULER, RULERS
from config.target_comp import PLAN, SEASON, TARGET_COMP
from config.logging_config import append_match_summary, append_round_record, setup_logging
import json

logger = setup_logging()

# Re-press "Batalla" at most this often while no match is running
SEARCH_RETRY_SECONDS = 8.0


# Tighter polling delays for snappy deploy reactions and fast orb sweeps
DEPLOY_WAIT = 0.20
BATTLE_POLL_WAIT = 0.26

# Dashboard IPC control flags (read live by MergeTacticsBot.run)
PAUSE_FLAG_PATH = os.path.join("logs", ".pause")
STOP_FLAG_PATH = os.path.join("logs", ".stop")

# Center of the bottom-right elixir drop badge (flying orbs travel here after tap)
ELIXIR_BADGE_CENTER = (
    (ELIXIR_RECT[0] + ELIXIR_RECT[2]) // 2,
    (ELIXIR_RECT[1] + ELIXIR_RECT[3]) // 2,
)


TRANSPORT_MODES = ("auto", "scrcpy", "adb")
DEFAULT_TRANSPORT_MODE = "auto"


def _reward_exclusive_tier(reward_id):
    """Return 1, 2, or 3 if `reward_id` belongs exclusively to one Season 12 tier, else None."""
    if not reward_id:
        return None
    if reward_id in ("extra_elixir", "steady_income", "equipment") or reward_id.startswith("equipment_"):
        return 1
    if reward_id in ("trait_dummy", "merge_elixir", "trait_emblem") or reward_id.startswith("trait_emblem_"):
        return 2
    if (
        reward_id in ("team_size", "troop_copy_3", "legendary_equipment")
        or reward_id.startswith("legendary_equipment_")
    ):
        return 3
    return None


def _is_valid_chained_options(new_opts, options_before, claimed_tier):
    """True only when `new_opts` looks like a genuine next-tier panel (never a fading old panel)."""
    if claimed_tier >= 3 or not new_opts:
        return False
    # At least one slot must display a genuinely new recognised icon (not just an icon fading to None).
    has_new_icon = False
    for idx, opt in enumerate(new_opts):
        if opt is None:
            continue
        prev = options_before[idx] if idx < len(options_before) else None
        if opt != prev:
            has_new_icon = True
        ex_tier = _reward_exclusive_tier(opt)
        if ex_tier is not None and ex_tier <= claimed_tier:
            return False
    return has_new_icon


class MergeTacticsBot:
    def __init__(
        self,
        ruler_id=DEFAULT_RULER,
        planner_mode=DEFAULT_PLANNER_MODE,
        transport_mode=DEFAULT_TRANSPORT_MODE,
        collect_dataset=False,
        record_flight=True,
    ):
        if transport_mode in ("auto", "scrcpy"):
            self.adb = ScrcpyController(ADB_PATH)
            if self.adb.stream_active:
                self.transport_active = (
                    "scrcpy+ctrl" if self.adb.control_active else "scrcpy+shell"
                )
            else:
                self.transport_active = "adb"
        else:
            self.adb = ADBController(ADB_PATH)
            self.transport_active = "adb"
        self.dataset_collector = AutoDatasetCollector(enabled=bool(collect_dataset))
        self.flight_recorder = FlightRecorder(enabled=bool(record_flight))
        self.image_processor = ImageProcessor()
        self.game_logic = GameLogic(
            self.adb,
            self.image_processor,
            ruler_id=ruler_id,
            planner_mode=planner_mode,
            dataset_collector=self.dataset_collector if collect_dataset else None,
        )
        self.async_runner = AsyncDecisionRunner()
        self.game_logic.planner.async_runner = self.async_runner
        self.game_logic.planner.flight_recorder = self.flight_recorder
        if getattr(self.game_logic.planner, "board_manager", None) is not None:
            self.game_logic.planner.board_manager.async_runner = self.async_runner
            self.game_logic.planner.board_manager.flight_recorder = self.flight_recorder
        self._lobby_idle_taps = 0
        self.last_elixir_value = 0
        self._deploy_played = False
        self._deploy_done_elixir = None
        self._last_phase = None
        self._last_deploy_ts = 0.0
        self._last_scan = 0.0
        self._last_quest_ts = 0.0
        self._last_reward_claimed_ts = 0.0
        self._last_reward_sig = None
        self._rulers_checked_round = 0
        self._battle_shop_buys = 0
        self._last_battle_shop_ts = 0.0
        self._idle_non_match_since = None
        self._last_dismiss_tap_ts = 0.0
        self._summary_logged = False
        self._pending_round_record = None
        self._modifier_captured_match = None
        self.watchdog = BotWatchdog()
        self._orb_taps = []
        self._orb_spot_hits = []
        self._orb_static_blacklist = []
        self._retry_popup_times = []
        self._retry_tpl = (
            cv2.imread(RETRY_CONNECTION_BUTTON)
            if os.path.isfile(RETRY_CONNECTION_BUTTON)
            else None
        )
        self.board_roster = {}
        with open("grid_positions.json") as f:
            grid = json.load(f)
        self.board_cells = [c for c in grid if c["name"].startswith("camp")]
        perc = getattr(self.game_logic.reader, "perception", None)
        vision_lbl = (
            "ONNX(0-tap)"
            if (perc is not None and perc.enabled)
            else ("SIFT+collect" if collect_dataset else "SIFT")
        )
        surr = getattr(self.game_logic.planner, "surrogate", None)
        surr_lbl = " | surrogate: ON" if (surr is not None and surr.ready) else ""
        logger.info(
            f"[BOT] season {SEASON} | ruler: {self.game_logic.planner.ruler.label} | "
            f"planner: {self.game_logic.planner_mode}{surr_lbl} | transport: {self.transport_active} | "
            f"vision: {vision_lbl} | plan: {', '.join(PLAN)}"
        )

    def scan_board(self, budget=8.0):
        """Tap board and bench cells and record the troop sitting in each.

        The unit panel that opens on tap shows the card portrait, so SIFT gives
        the troop name (no panel = empty cell). Reads what is actually deployed,
        not just what the bot bought. Time-boxed so it does not eat the round.
        """
        start = time.time()
        roster = {}
        cells = [(c["name"], self._cell_center(c)) for c in self.board_cells]
        cells += [(f"banquillo[{i}]", (cx, cy)) for i, (cx, cy) in enumerate(BENCH_CELLS)]
        for name, (cx, cy) in cells:
            if time.time() - start > budget:
                break
            roster[name] = self._identify_at(cx, cy)
        self.board_roster = roster
        field = [v for k, v in roster.items() if v and k.startswith("camp")]
        bench = [v for k, v in roster.items() if v and k.startswith("banquillo")]
        logger.info(f"[BOARD] field({len(field)}): {field} | bench({len(bench)}): {bench}")
        self._last_scan = time.time()
        return roster

    @staticmethod
    def _cell_center(cell):
        x0, y0, x1, y1 = cell["rect"]
        return (x0 + x1) // 2, (y0 + y1) // 2

    def _identify_at(self, x, y):
        self.adb.tap(x, y)
        time.sleep(0.35)
        name = self.game_logic.reader.identify_unit(self.adb.screenshot())
        # Close the panel if one opened (tap outside it)
        self.adb.tap(*PANEL_CLOSE_TAP)
        time.sleep(0.25)
        return name

    def sell_off_comp(self):
        """Sell board troops that are not in the season target comp.

        Reads each occupied cell, taps it, and if the troop is off-comp sells it
        with the panel's sell button. Frees board space so the comp can grow.
        """
        sold = []
        for cell in self.board_cells:
            cx, cy = self._cell_center(cell)
            self.adb.tap(cx, cy)
            time.sleep(0.4)
            screen = self.adb.screenshot()
            name = self.game_logic.reader.identify_unit(screen)
            if name is None:
                continue
            if name in TARGET_COMP:
                self.adb.tap(*PANEL_CLOSE_TAP)
                time.sleep(0.2)
                continue
            pos = self.image_processor.find_template(
                screen, SELL_BUTTON, SELL_THRESHOLD
            )
            if pos:
                logger.info(f"[SELL] off-comp {name} at {cell['name']}")
                self.adb.tap(*pos)
                sold.append(name)
                time.sleep(0.5)
            else:
                self.adb.tap(*PANEL_CLOSE_TAP)
                time.sleep(0.2)
        return sold

    @staticmethod
    def _is_flying_orb_echo(x, y, tx, ty, age_s):
        """True if `(x, y)` is likely the already-tapped orb `(tx, ty)` flying to the elixir bar."""
        if age_s > ORB_FLIGHT_COOLDOWN:
            return False
        ex, ey = ELIXIR_BADGE_CENTER
        vx, vy = ex - tx, ey - ty
        seg_len_sq = vx * vx + vy * vy
        if seg_len_sq <= 1:
            return False
        # Projection parameter t along segment (tx, ty) -> (ex, ey)
        t = ((x - tx) * vx + (y - ty) * vy) / float(seg_len_sq)
        if t < -0.05 or t > 1.05:
            return False
        t_clamped = max(0.0, min(1.0, t))
        px = tx + t_clamped * vx
        py = ty + t_clamped * vy
        dist_sq = (x - px) ** 2 + (y - py) ** 2
        return dist_sq <= ORB_FLIGHT_CORRIDOR_PX ** 2

    def collect_orbs(self, screen, is_battle=None):
        """Tap all elixir / gold orbs lying on the arena in a single fast ADB batch.

        Static-glow blacklisting is restricted to `battle` phase so a real gold/troop
        orb waiting during `deploy` (e.g. while freeing a full bench slot) is NEVER
        blacklisted for the round!
        """
        if is_battle is None:
            is_battle = getattr(self, "_last_phase", None) != "deploy"
        now = time.time()
        self._orb_taps = [
            (x, y, ts) for x, y, ts in self._orb_taps if now - ts < ORB_TAP_COOLDOWN
        ]
        targets = []
        for x, y in self.game_logic.reader.orbs(screen):
            if is_battle and any(
                abs(x - bx) <= 30 and abs(y - by) <= 30
                for bx, by in self._orb_static_blacklist
            ):
                continue
            if any(
                (abs(x - tx) < ORB_DEDUP_RADIUS and abs(y - ty) < ORB_DEDUP_RADIUS)
                or self._is_flying_orb_echo(x, y, tx, ty, now - ts)
                for tx, ty, ts in self._orb_taps
            ):
                continue
            if is_battle:
                # Persistent static glow guard (battle only): combat VFX at fixed
                # pixels reappear across cooldowns and should be blacklisted.
                matched_spot = None
                for entry in self._orb_spot_hits:
                    if abs(x - entry[0]) <= 25 and abs(y - entry[1]) <= 25:
                        matched_spot = entry
                        break
                if matched_spot is not None:
                    matched_spot[2] += 1
                    if matched_spot[2] >= 2:
                        self._orb_static_blacklist.append((x, y))
                        logger.info(
                            f"[ORB] blacklisting persistent static glow at ({x}, {y}) for this round"
                        )
                        continue
                else:
                    self._orb_spot_hits.append([x, y, 1])
            targets.append((x, y))
            self._orb_taps.append((x, y, now))
        if not targets:
            return 0
        logger.info(f"[ORB] collecting {len(targets)} orb(s) at {targets}")
        self.adb.tap_many(targets, delay_s=0.04)
        self.game_logic.run_state.total_orbs += len(targets)
        return len(targets)

    def _reset_match_runtime_state(self):
        """Clear per-match runtime timers/caches before starting a new match."""
        self._deploy_played = False
        self._deploy_done_elixir = None
        self._last_phase = None
        self._last_deploy_ts = 0.0
        self._last_quest_ts = 0.0
        self._summary_logged = False
        self._pending_round_record = None
        self._last_reward_claimed_ts = 0.0
        self._last_reward_sig = None
        self._rulers_checked_round = 0
        self._battle_shop_buys = 0
        self._last_battle_shop_ts = 0.0
        self._orb_taps = []
        self._orb_spot_hits = []
        self._orb_static_blacklist = []
        self._lobby_idle_taps = 0
        if hasattr(self, "watchdog") and hasattr(self.watchdog, "reset"):
            self.watchdog.reset()

    def search_match(self, screen):
        """Press the lobby 'Batalla' button to start a match"""
        pos = self.image_processor.find_template(screen, SEARCH_BUTTON, SEARCH_THRESHOLD)
        if not pos:
            return False
        logger.info(f"[SEARCH] pressing Batalla at {pos}")
        self.adb.tap(*pos)
        self._reset_match_runtime_state()
        self.game_logic.start_run()
        rec = getattr(self, "flight_recorder", None)
        if rec is not None:
            rec.start_match(self.game_logic.run_state.match_id)
        time.sleep(2.0)
        return True

    def save_unknown_rewards(self, screen, options):
        """Keep the icon of a reward the bot cannot name, to label it later"""
        if screen is None:
            return
        os.makedirs(UNKNOWN_REWARD_DIR, exist_ok=True)
        for index, name in enumerate(options):
            if name is not None:
                continue
            x0, y0, x1, y1 = REWARD_ICON_RECTS[index]
            crop = screen[y0:y1, x0:x1]
            if crop.size == 0 or float(crop.mean()) > 215.0:
                continue
            path = os.path.join(
                UNKNOWN_REWARD_DIR, f"unknown_{int(time.time())}_{index}.png"
            )
            cv2.imwrite(path, crop)
            logger.info(f"[QUEST] unknown reward icon saved to {path}")

    def take_reward(self, screen):
        """Pick a row of the open quest reward panel.

        The best reward the bot can name wins (including troop copies recognised
        by SIFT, prioritised when they match our plan or owned troops); when
        neither icon is known it takes the top row.
        """
        options = self.game_logic.reader.reward_options(screen)
        if None in options:
            # Wait reactively for the white pop-in flash animation to fade
            known_before = sum(1 for o in options if o is not None)
            best_box = [screen, options, known_before]

            def _icons_settled(f):
                if f is None:
                    return False
                if not self.game_logic.reader.reward_panel_open(f):
                    return "closed"
                opts = self.game_logic.reader.reward_options(f)
                known_now = sum(1 for o in opts if o is not None)
                if known_now > best_box[2]:
                    best_box[0], best_box[1], best_box[2] = f, opts, known_now
                return known_now >= len(opts) and len(opts) > 0

            _, settle_ev = wait_for_frame(
                self.adb,
                _icons_settled,
                timeout_s=0.60,
                poll_s=0.07,
                min_wait_s=0.12,
                fallback_sleep_s=0.28,
            )
            if settle_ev == "closed":
                logger.info("[QUEST] reward panel closed while icons settled; skipping phantom claim")
                return None
            screen, options = best_box[0], best_box[1]
        state = self.game_logic.run_state
        tier = min(3, len(state.rewards_taken) + 1)
        since_last_claim = time.time() - self._last_reward_claimed_ts
        reward_sig = (state.round_num, tuple(options))
        is_duplicate_panel = (
            self._last_reward_sig == reward_sig and since_last_claim < 4.0
        )
        # Guard against a fading lower-tier panel re-entering take_reward right after claim
        # (e.g. fading T1 icons misread as another T1 reward while tier already advanced to T2).
        is_stale_lower_tier = (
            not is_duplicate_panel
            and len(state.rewards_taken) >= 1
            and since_last_claim < 4.0
            and any(
                (ex_t := _reward_exclusive_tier(opt)) is not None and ex_t < tier
                for opt in options
            )
        )
        if is_stale_lower_tier:
            _, closed_on_own = wait_for_frame(
                self.adb,
                lambda f: f is not None and not self.game_logic.reader.reward_panel_open(f),
                timeout_s=0.25,
                poll_s=0.05,
                min_wait_s=0.12,
                fallback_sleep_s=0.20,
            )
            if closed_on_own:
                logger.info(
                    f"[QUEST] fading lower-tier panel {options} closed on its own (tier=T{tier}); skipping phantom claim"
                )
                return None
            logger.info(
                f"[QUEST] stale lower-tier panel {options} seen within 4s (tier=T{tier}); closing without double-credit"
            )
            self.adb.tap(*REWARD_OPTION_CENTERS[0])
            wait_for_frame(
                self.adb,
                lambda f: f is not None and not self.game_logic.reader.reward_panel_open(f),
                timeout_s=0.75,
                poll_s=0.05,
                min_wait_s=0.14,
                fallback_sleep_s=0.35,
            )
            return None
        self.save_unknown_rewards(screen, options)
        best = choose_ids(
            [name for name in options if name],
            plan=state.plan,
            owned=set(state.copies),
            tier=tier,
            copies=state.copies,
            round_num=state.round_num,
            hp=state.current_hp,
        )
        index = options.index(best) if best in options else 0
        if is_duplicate_panel:
            logger.info(
                f"[QUEST] duplicate reward panel {options} seen within 4s; tapping to close without double-credit"
            )
            self.adb.tap(*REWARD_OPTION_CENTERS[index])
            wait_for_frame(
                self.adb,
                lambda f: f is not None and not self.game_logic.reader.reward_panel_open(f),
                timeout_s=0.75,
                poll_s=0.05,
                min_wait_s=0.14,
                fallback_sleep_s=0.35,
            )
            return None
        logger.info(f"[QUEST] T{tier} rewards {options} -> row {index} ({best or 'unknown'})")
        options_before = tuple(options)

        def _reward_accepted(f):
            if f is None:
                return False
            if not self.game_logic.reader.reward_panel_open(f):
                return "closed"
            # When a heavy HP drop unlocks two tiers simultaneously, claiming T1/T2
            # transitions directly into the next tier's panel without closing in between.
            # Reject fading partial/lower-tier icons so single-tier fade-out never triggers.
            new_opts = tuple(self.game_logic.reader.reward_options(f))
            if _is_valid_chained_options(new_opts, options_before, tier):
                return "chained"
            return False

        t_pick = time.monotonic()
        self.adb.tap(*REWARD_OPTION_CENTERS[index])
        _, acc_ev = wait_for_frame(
            self.adb,
            _reward_accepted,
            timeout_s=0.90,
            poll_s=0.05,
            min_wait_s=0.14,
            after_ts=t_pick,
            fallback_sleep_s=0.42,
        )
        if not acc_ev:
            # The first tap did not register (live matches are busy), so tap the
            # same row again instead of choosing a second reward.
            t_pick2 = time.monotonic()
            self.adb.tap(*REWARD_OPTION_CENTERS[index])
            _, acc_ev = wait_for_frame(
                self.adb,
                _reward_accepted,
                timeout_s=0.90,
                poll_s=0.05,
                min_wait_s=0.14,
                after_ts=t_pick2,
                fallback_sleep_s=0.35,
            )
        if not acc_ev:
            logger.warning(
                "[QUEST] reward panel did not close after 2 taps; deferring without double-credit"
            )
            return None
        if acc_ev == "chained" and is_fast_transport(self.adb):
            # Confirm the next-tier panel actually stays open rather than closing
            # mid-fade-out (which would cause a spurious chained log or phantom claim).
            _, closed_after = wait_for_frame(
                self.adb,
                lambda f: f is not None and not self.game_logic.reader.reward_panel_open(f),
                timeout_s=0.22,
                poll_s=0.05,
                min_wait_s=0.14,
            )
            if closed_after:
                acc_ev = "closed"
        if acc_ev == "chained":
            logger.info("[QUEST] chained next-tier reward panel detected immediately after claim")
        # Confirm panel stays closed (prevents scrcpy fade-out flicker from re-entering take_reward)
        elif getattr(self.adb, "stream_active", False):
            time.sleep(0.14)
        self._last_reward_claimed_ts = time.time()
        self._last_reward_sig = reward_sig
        if best == "team_size":
            state.has_extra_team_size = True
            logger.info("[QUEST] +1 team size unlocked (max board cap raised to 7)")
        elif best == "trait_dummy":
            state.num_dummies = getattr(state, "num_dummies", 0) + 1
            logger.info(
                f"[QUEST] Trait Dummy #{state.num_dummies} unlocked "
                f"(board visual cap +1, frontline tank priority)"
            )
        elif best and best.startswith("troop_copy:") and len(state.rewards_taken) < 3:
            troop = best.split(":", 1)[1]
            gain = 1 if tier == 1 else (2 if tier == 2 else 4)
            state.copies[troop] = state.copies.get(troop, 0) + gain
            if state.copies[troop] >= 4 and hasattr(state, "pending_sell"):
                state.pending_sell.discard(troop)
            logger.info(
                f"[QUEST] +{gain} copies of {troop} tracked ({state.star(troop)}*)"
            )
        elif is_equippable_reward(best):
            state.pending_items.append(best)
            logger.info(
                f"[QUEST] queued equippable item '{best}' for live drag-equip "
                f"(pending={len(state.pending_items)})"
            )
        claimed = best or "unknown"
        state.rewards_taken.append(claimed)
        return claimed

    def claim_quest_reward(self, screen=None):
        """Claim a ready Ruler Quest reward, and return what was taken, if any"""
        screen = screen if screen is not None else self.adb.screenshot()
        icon = self.game_logic.reader.quest_icon(screen)
        if not icon:
            return None
        logger.info(f"[QUEST] reward ready, tapping the icon at {icon}")
        t_q = time.monotonic()
        self.adb.tap(*icon)
        screen, is_open = wait_for_frame(
            self.adb,
            lambda f: self.game_logic.reader.reward_panel_open(f),
            timeout_s=0.85,
            poll_s=0.05,
            min_wait_s=0.14,
            after_ts=t_q,
            fallback_sleep_s=0.55,
        )
        if not is_open:
            # The icon opened the quest page instead of a reward: close it.
            self.adb.tap(*PANEL_CLOSE_TAP)
            time.sleep(0.2)
            return None
        return self.take_reward(screen)

    def _flush_pending_round(self, hp_end=None, final_place=None):
        """Resolve and append the previous round's telemetry record to logs/rounds.jsonl."""
        rec = self._pending_round_record
        if rec is None:
            return
        self._pending_round_record = None
        hp_start = rec.get("hp_start")
        if hp_end is not None and hp_start is not None:
            rec["hp_end"] = hp_end
            rec["hp_delta"] = hp_end - hp_start
            rec["result"] = "loss" if hp_end < hp_start else "win"
        else:
            rec["hp_end"] = hp_end
            rec["hp_delta"] = None
            rec["result"] = "unknown"
        if final_place in (1, 2, 3, 4):
            rec["final_place"] = final_place
            # When eliminated (#2/#3/#4), the top HP bar disappears on the results
            # screen so hp_end stays at the previous round's HP; mark loss explicitly.
            if final_place in (2, 3, 4) and rec.get("result") in ("win", "unknown"):
                rec["result"] = "loss"
        append_round_record(rec)

    def _log_match_summary(self):
        """Log and persist the completed match summary to logs/matches.log (once per match)."""
        if self._summary_logged:
            return
        state = self.game_logic.run_state
        if state.round_num <= 1 and not state.purchases and state.total_orbs == 0:
            return
        self._flush_pending_round(hp_end=state.current_hp, final_place=state.final_place)
        line = state.match_summary(self.game_logic.planner.ruler.label)
        logger.info(f"[SUMMARY] {line}")
        append_match_summary(line)
        rec = getattr(self, "flight_recorder", None)
        if rec is not None:
            rec.finish_match(state=state, summary_line=line)
        self._summary_logged = True

    def handle_disconnect_popup(self, screen):
        """Detect Clash Royale 'Conexión perdida / Reintentar' modal (< 0.3 ms) and reconnect.

        If 3 disconnect popups happen within 90s, toggles tablet Wi-Fi via ADB to
        force a clean network handshake before tapping Reintentar.
        """
        if screen is None or getattr(self, "_retry_tpl", None) is None:
            return False
        x0, y0, x1, y1 = RETRY_CONNECTION_RECT
        roi = screen[y0:y1, x0:x1]
        tpl = self._retry_tpl
        if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
            return False
        res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < RETRY_CONNECTION_THRESHOLD:
            return False

        cx = x0 + loc[0] + tpl.shape[1] // 2
        cy = y0 + loc[1] + tpl.shape[0] // 2
        now = time.time()
        self._retry_popup_times = [t for t in self._retry_popup_times if now - t < 90.0]
        self._retry_popup_times.append(now)

        if len(self._retry_popup_times) >= 3 and hasattr(self.adb, "_adb_cmd"):
            import subprocess

            logger.warning(
                f"[NET] {len(self._retry_popup_times)} disconnect popups in 90s -> cycling tablet Wi-Fi"
            )
            try:
                subprocess.run(self.adb._adb_cmd("shell", "svc", "wifi", "disable"), timeout=5)
                time.sleep(2.5)
                subprocess.run(self.adb._adb_cmd("shell", "svc", "wifi", "enable"), timeout=5)
                time.sleep(6.0)
            except Exception as e:
                logger.warning(f"[NET] Wi-Fi cycle failed: {e}")
            self._retry_popup_times.clear()

        logger.warning(
            f"[NET] Conexión perdida popup detected (TM={score:.2f}) -> tapping Reintentar at ({cx}, {cy})"
        )
        rec = getattr(self, "flight_recorder", None)
        if rec is not None and getattr(self, "game_logic", None) is not None:
            rec.record_anomaly_frame(
                screen,
                self.game_logic.run_state,
                "net_disconnect",
                f"TM={score:.2f}",
                reader=self.game_logic.reader,
            )
        t_retry = time.monotonic()
        was_battle = (self._last_phase == "battle")
        self.adb.tap(cx, cy)
        self._deploy_played = False
        self._deploy_done_elixir = None
        # Preserve `battle` across reconnect so returning into next round's `deploy`
        # still triggers `on_new_round()` instead of freezing `state.round_num`!
        self._last_phase = "battle" if was_battle else None
        self._idle_non_match_since = None
        self._orb_taps = []
        self._orb_spot_hits = []
        self._orb_static_blacklist = []
        # Reset watchdog timers & counters so reconnect reload never trips stale_round / frozen_frame
        if hasattr(self, "watchdog") and hasattr(self.watchdog, "reset"):
            self.watchdog.reset()

        def _reconnected(f):
            if f is None or getattr(self, "game_logic", None) is None:
                return False
            ph = self.game_logic.phase(f)
            if ph == "battle":
                return True
            if ph == "deploy":
                ip = getattr(self, "image_processor", None)
                if ip is None:
                    return True
                return ip.read_elixir(f, list(ELIXIR_RECT), force=True) is not None
            return False

        wait_for_frame(
            self.adb,
            _reconnected,
            timeout_s=6.0,
            poll_s=0.25,
            min_wait_s=1.5,
            after_ts=t_retry,
            fallback_sleep_s=5.0,
        )
        return True

    def handle_end_screen(self, screen, stop_on_rematch=False):
        """Leave the results/elimination screens and start the next match.

        Returns 'finished' when `stop_on_rematch=True` and the results screen
        is reached, True when an end button was tapped, or False otherwise.
        """
        for name, template in END_BUTTONS.items():
            pos = self.image_processor.find_template(screen, template, END_BUTTON_THRESHOLD)
            if not pos:
                continue
            if name == "rematch":
                place = self.game_logic.reader.results_placement(screen)
                if place is None:
                    _, place = wait_for_frame(
                        self.adb,
                        lambda f: self.game_logic.reader.results_placement(f),
                        timeout_s=1.40,
                        poll_s=0.08,
                        min_wait_s=0.12,
                        fallback_sleep_s=0.40,
                    )
                if place is not None:
                    self.game_logic.run_state.final_place = place
                    logger.info(f"[END] final placement detected: #{place}/4")
            if name == "rematch" and stop_on_rematch:
                logger.info("[END] results screen reached (match complete)")
                self._log_match_summary()
                return "finished"
            logger.info(f"[END] tapping {name} at {pos}")
            self.adb.tap(*pos)
            if name == "rematch":
                self._log_match_summary()
                self._reset_match_runtime_state()
                self.game_logic.start_run()
                rec = getattr(self, "flight_recorder", None)
                if rec is not None:
                    rec.start_match(self.game_logic.run_state.match_id)
                time.sleep(0.8)
                return "rematch"
            time.sleep(0.8)
            return True
        return False

    def battle_shop_cycle(self, screen):
        """Buy positive-EV merges / free Spear Goblin refreshes during `Fase de batalla`.

        Verified on live Match 2 (`06:01`): shop purchases remain active during
        combat, letting the bot pull contested merges out of the shared pool and
        refresh the shop before deploy starts. Verifies elixir/shop change on
        the next frame before updating `RunState` so battle-end transitions
        never desync tracked copies.
        """
        if screen is None or self._battle_shop_buys >= 6:
            return False
        now = time.time()
        if now - self._last_battle_shop_ts < 0.85:
            return False
        planner = getattr(self.game_logic, "planner", None)
        if planner is None or not hasattr(planner, "choose_battle_action"):
            return False
        reader = self.game_logic.reader
        state = self.game_logic.run_state
        if reader.reward_panel_open(screen):
            return False

        elixir = self.image_processor.read_elixir(screen, list(ELIXIR_RECT), force=True)
        free_first = planner._is_free_first_buy(state)
        if elixir is None or (elixir < 2 and not free_first):
            return False

        bench_occ = len(reader.occupied_bench_slots(screen))
        if bench_occ >= 5:
            return False

        cards = reader.shop_cards(screen)
        if not cards:
            self._last_battle_shop_ts = now
            return False

        card, tag = planner.choose_battle_action(
            cards, elixir, state, bench_occupied_count=bench_occ
        )
        self._last_battle_shop_ts = now
        if card is None:
            return False

        eff_cost = planner._effective_cost(card, state)
        before_names = tuple(c.name for c in cards)
        t_tap = time.monotonic()
        self.adb.tap(*card.center)

        def _buy_settled(f):
            if f is None:
                return False
            if self.game_logic.phase(f) != "battle":
                return "phase_changed"
            el_now = self.image_processor.read_elixir(f, list(ELIXIR_RECT), force=True)
            # Only treat an elixir DROP as direct proof of a paid buy! An elixir INCREASE
            # during battle comes from an orb/trait grant and must still confirm shop change.
            if el_now is not None and eff_cost > 0 and el_now < elixir:
                return ("elixir", el_now)
            if eff_cost == 0 or card.is_merge or (el_now is not None and el_now > elixir):
                now_names = tuple(c.name for c in reader.shop_cards(f))
                if now_names and now_names != before_names:
                    return ("shop", el_now)
            return False

        after_frame, ev = wait_for_frame(
            self.adb,
            _buy_settled,
            timeout_s=0.55,
            poll_s=0.06,
            min_wait_s=0.14,
            after_ts=t_tap,
            fallback_sleep_s=0.22,
        )
        if not ev or ev == "phase_changed":
            return False

        after_elixir = ev[1] if isinstance(ev, tuple) else None
        if after_elixir is None and after_frame is not None:
            after_elixir = self.image_processor.read_elixir(
                after_frame, list(ELIXIR_RECT), force=True
            )

        is_cycle = tag in ("spear_cycle", "merge_sell", "cycle")
        state.buy(
            card.name,
            cost=eff_cost,
            is_cycle=is_cycle,
            from_merge_arrow=card.is_merge,
        )
        state.round_buys_list.append(
            {"name": card.name, "cost": eff_cost, "tag": f"battle_{tag}"}
        )
        if after_elixir is not None:
            self.last_elixir_value = after_elixir
            state.last_round_end_elixir = after_elixir
        pt = getattr(planner, "pool_tracker", None)
        if pt is not None and hasattr(pt, "record_own_buy"):
            pt.record_own_buy(card.name)
        self._battle_shop_buys += 1
        logger.info(
            f"[BATTLE-SHOP] R{state.round_num} bought {card.name} "
            f"(cost={eff_cost}, tag={tag}, elixir {elixir}->{after_elixir}, bench={bench_occ}/5)"
        )
        return True

    def handle_deploy_phase(self, screen):
        """Buy, merge, and sell with the round's elixir; returns the planner summary"""
        now = time.time()
        # Rounds are ~25s apart; a much longer gap means a new match started.
        if self._last_deploy_ts > 0 and now - self._last_deploy_ts > 90:
            self._log_match_summary()
            self._summary_logged = False
            self.game_logic.start_run()
            self._last_phase = None
        self._last_deploy_ts = now

        rec = getattr(self, "flight_recorder", None)
        if rec is not None and not self._deploy_played:
            rec.record_round_snapshot(
                screen,
                self.game_logic.run_state,
                tag="start",
                reader=self.game_logic.reader,
                extra={"elixir": self.last_elixir_value},
            )

        summary = self.game_logic.deploy_phase(screen, orb_collector=self.collect_orbs)
        if summary["elixir"] is not None:
            self.last_elixir_value = summary["elixir"]
        if rec is not None and summary.get("reason") not in ("no_cards", "no_elixir"):
            end_frame = (
                self.adb.screenshot()
                if hasattr(self.adb, "screenshot")
                else screen
            )
            if end_frame is None:
                end_frame = screen
            rec.record_round_snapshot(
                end_frame,
                self.game_logic.run_state,
                tag="end",
                reader=self.game_logic.reader,
                extra={
                    "elixir": summary.get("elixir"),
                    "note": summary.get("reason") or "",
                },
            )
        if summary.get("reason") not in ("no_cards", "no_elixir"):
            state = self.game_logic.run_state
            if getattr(state, "_all_hps", None) is None and hasattr(self.game_logic.reader, "all_players_hp"):
                fresh_hp_frame = self.adb.screenshot() if hasattr(self.adb, "screenshot") else screen
                ah, ss = self.game_logic.reader.all_players_hp(fresh_hp_frame)
                if ah and any(h > 0 for h in ah):
                    state._all_hps = ah
                    state._self_slot = ss
                    state._alive_count = sum(1 for h in ah if h > 0)
            self._pending_round_record = state.build_round_record(
                ruler_id=self.game_logic.planner.ruler.id,
                board_actions=summary.get("board_actions"),
                reason=summary.get("reason"),
                elixir_end=summary.get("elixir"),
            )
            self._pending_round_record["planner"] = self.game_logic.planner_mode
            all_hps = getattr(state, "_all_hps", None)
            if all_hps:
                self._pending_round_record["all_hps"] = list(all_hps)
        return summary

    def _emit_progress(self, matches_done, max_matches, phase):
        """Emit a compact structured [PROGRESS] log line on state transitions for live dashboards."""
        st = self.game_logic.run_state
        cur_match = matches_done + (1 if phase in ("deploy", "battle") else 0)
        sig = (cur_match, max_matches or 0, st.round_num, phase, st.current_hp)
        if getattr(self, "_last_progress_sig", None) == sig:
            return
        self._last_progress_sig = sig
        logger.info(
            f"[PROGRESS] match={cur_match}/{max_matches or 0} "
            f"round={st.round_num} phase={phase} hp={st.current_hp}"
        )

    def run(self, auto_search=True, duration=None, max_matches=None):
        deadline = time.time() + duration if duration else None
        last_search = 0.0
        matches_done = 0
        match_started = False
        was_paused = False
        self._last_progress_sig = None

        # Clear any stale stop flag left over from a previous run
        try:
            if os.path.isfile(STOP_FLAG_PATH):
                os.remove(STOP_FLAG_PATH)
        except OSError:
            pass

        logger.info(
            "[BOT] running"
            + (" (auto search)" if auto_search else "")
            + (f" (max {max_matches} match)" if max_matches else "")
        )

        while True:
            if deadline and time.time() >= deadline:
                logger.info("[BOT] duration reached, stopping")
                break

            if os.path.isfile(STOP_FLAG_PATH):
                try:
                    os.remove(STOP_FLAG_PATH)
                except OSError:
                    pass
                logger.info("[BOT] stop signal received (logs/.stop), exiting cleanly")
                break

            if os.path.isfile(PAUSE_FLAG_PATH):
                if not was_paused:
                    was_paused = True
                    logger.info("[BOT] paused (logs/.pause) — waiting for resume")
                    self._emit_progress(matches_done, max_matches, "paused")
                time.sleep(0.4)
                continue
            elif was_paused:
                was_paused = False
                logger.info("[BOT] resumed")

            try:
                screen = self.adb.screenshot()
            except Exception as e:
                wd_err = self.watchdog.record_error(f"screenshot_failed: {e}")
                logger.error(f"[BOT] screenshot failed: {e} | watchdog={wd_err.action}")
                if wd_err.action == "reconnect" and hasattr(self.adb, "connect"):
                    try:
                        self.adb.connect()
                    except Exception:
                        pass
                elif wd_err.action == "stop":
                    logger.error(f"[WATCHDOG] stopping bot: {wd_err.reason}")
                    break
                time.sleep(ERROR_DELAY)
                continue

            if self.handle_disconnect_popup(screen):
                continue

            if self.game_logic.reader.reward_panel_open(screen):
                # The panel covers the shop and the elixir badge: take the reward
                # before anything reads the board.
                if self.take_reward(screen):
                    self._deploy_played = False
                    st = self.game_logic.run_state
                    if (
                        self.game_logic.planner.ruler.id == "royale_king"
                        and len(st.rewards_taken) < min(3, (10 - st.current_hp) // 3)
                    ):
                        self._last_quest_ts = 0.0
                continue

            # Check the tiny top-left phase ROI FIRST (<1ms) to skip expensive
            # full-screen end-button template scans on every active match frame.
            phase = self.game_logic.phase(screen)
            wd_st = self.watchdog.record_frame(
                screen, phase=phase, round_num=self.game_logic.run_state.round_num
            )
            if wd_st.action == "reconnect":
                logger.warning(f"[WATCHDOG] {wd_st.reason}")
                if "frozen_frame" in wd_st.reason and hasattr(self.adb, "stop_scrcpy"):
                    try:
                        self.adb.stop_scrcpy()
                    except Exception:
                        pass
                if hasattr(self.adb, "connect"):
                    try:
                        self.adb.connect()
                    except Exception:
                        pass
            elif wd_st.action == "stop":
                logger.error(f"[WATCHDOG] stopping bot: {wd_st.reason}")
                break

            if phase == "deploy":
                match_started = True
                self._idle_non_match_since = None
                self._emit_progress(matches_done, max_matches, "deploy")
                if self._last_phase == "battle":
                    hp = self.game_logic.reader.player_hp(screen)
                    self._flush_pending_round(hp_end=hp if hp is not None else self.game_logic.run_state.current_hp)
                    if hasattr(self.game_logic, "on_new_round"):
                        self.game_logic.on_new_round()
                    self._orb_spot_hits = []
                    self._orb_static_blacklist = []
                    self._battle_shop_buys = 0
                    if hp is not None:
                        self.game_logic.run_state.observe_hp(hp)
                        self.game_logic.run_state.round_start_hp = self.game_logic.run_state.current_hp
                    self._deploy_played = False
                    self._deploy_done_elixir = None
                self._last_phase = "deploy"

                hp = self.game_logic.reader.player_hp(screen)
                if hp is not None:
                    self.game_logic.run_state.observe_hp(hp)

                # Read all 4 players' HPs from the top bar (< 2 ms) for 4-player ICM equity
                if screen is not None and hasattr(self.game_logic.reader, "all_players_hp"):
                    all_hps, self_slot = self.game_logic.reader.all_players_hp(screen)
                    if all_hps and any(h > 0 for h in all_hps):
                        st_hp = self.game_logic.run_state
                        st_hp._all_hps = all_hps
                        st_hp._self_slot = self_slot
                        st_hp._alive_count = sum(1 for h in all_hps if h > 0)

                # Lot 2 (0-tap < 2 ms): detect Ghost Round & alive opponent rulers for macro tempo
                if screen is not None:
                    st_bar = self.game_logic.run_state
                    if hasattr(self.game_logic.reader, "top_bar_matchup"):
                        mu = self.game_logic.reader.top_bar_matchup(screen)
                        opp_slot = mu.get("opp_slot") if mu else None
                        all_hps_bar = getattr(st_bar, "_all_hps", None)
                        opp_zero_hp = (
                            all_hps_bar is not None
                            and opp_slot is not None
                            and 0 <= opp_slot < len(all_hps_bar)
                            and all_hps_bar[opp_slot] == 0
                        )
                        if mu and (mu.get("opp_is_ghost") or opp_zero_hp) and not st_bar.next_opp_is_ghost:
                            st_bar.next_opp_is_ghost = True
                            logger.info(
                                f"[SCOUT] R{st_bar.round_num} ghost opponent detected (slot {opp_slot}) "
                                f"-> greedy econ hold enabled"
                            )
                    if (
                        hasattr(self.game_logic.reader, "alive_opponent_rulers")
                        and getattr(self, "_rulers_checked_round", 0) != st_bar.round_num
                    ):
                        self._rulers_checked_round = st_bar.round_num
                        rulers = self.game_logic.reader.alive_opponent_rulers(screen)
                        if rulers:
                            st_bar.alive_opp_rulers = rulers
                            logger.info(f"[SCOUT] R{st_bar.round_num} alive opponent rulers: {rulers}")

                # Live Round 1 match modifier detection (0 taps, < 2ms): identifies
                # active league modifier from its language-independent hexagonal badge
                # and saves unknown banners for future template expansion.
                st_mod = self.game_logic.run_state
                if (
                    st_mod.round_num == 1
                    and st_mod.modifier is None
                    and screen is not None
                    and hasattr(self.game_logic.reader, "detect_modifier")
                ):
                    if hasattr(self.game_logic.reader, "detect_modifier_info"):
                        mod_id, mod_method, mod_score = self.game_logic.reader.detect_modifier_info(screen)
                    else:
                        mod_id, mod_method, mod_score = self.game_logic.reader.detect_modifier(screen), "TM", 1.0
                    if mod_id is not None:
                        st_mod.modifier = mod_id
                        mod_prof = get_modifier(mod_id)
                        logger.info(
                            f"[MOD] R1 match modifier detected: {mod_id} ({mod_prof.label}) "
                            f"[{mod_method}={mod_score:.2f}]"
                        )
                        if mod_method == "SIFT":
                            try:
                                mod_dir = os.path.join("debug_images", "modifiers")
                                os.makedirs(mod_dir, exist_ok=True)
                                verifies = [
                                    f for f in os.listdir(mod_dir) if f.startswith("verify_")
                                ]
                                if len(verifies) < 10:
                                    v_path = os.path.join(
                                        mod_dir, f"verify_{mod_id}_{st_mod.match_id}.png"
                                    )
                                    cv2.imwrite(v_path, screen)
                                    logger.info(f"[MOD] saved SIFT verification snapshot to {v_path}")
                            except Exception:
                                pass
                    elif (
                        getattr(self, "_modifier_captured_match", None) != st_mod.match_id
                        and self.game_logic.reader.has_modifier_banner(screen)
                    ):
                        self._modifier_captured_match = st_mod.match_id
                        try:
                            mod_dir = os.path.join("debug_images", "modifiers")
                            os.makedirs(mod_dir, exist_ok=True)
                            unknowns = [
                                f for f in os.listdir(mod_dir) if f.startswith("unknown_")
                            ]
                            if len(unknowns) < 15:
                                mod_path = os.path.join(mod_dir, f"unknown_{st_mod.match_id}.png")
                                cv2.imwrite(mod_path, screen)
                                logger.info(f"[MOD] unknown R1 modifier banner saved to {mod_path}")
                        except Exception:
                            pass

                collected = self.collect_orbs(screen)

                # Claim any ready Ruler Quest reward immediately! If our HP drop
                # proves a milestone just unlocked (3/6/9 HP lost) and the gold
                # sunburst animation is still playing after Royal Commission (M2 R4
                # 6->2 HP), poll reactively up to 1.8s instead of a single 0.8s sleep!
                if time.time() - self._last_quest_ts > 3.5:
                    q_icon = self.game_logic.reader.quest_icon(screen)
                    expected_q = (
                        min(3, (10 - self.game_logic.run_state.current_hp) // 3)
                        if self.game_logic.planner.ruler.id == "royale_king"
                        else 0
                    )
                    if not q_icon and len(self.game_logic.run_state.rewards_taken) < expected_q:
                        fresh_q, found_q = wait_for_frame(
                            self.adb,
                            lambda f: (
                                self.game_logic.reader.quest_icon(f)
                                if (f is not None and self.game_logic.phase(f) == "deploy")
                                else False
                            ),
                            timeout_s=1.80,
                            poll_s=0.10,
                            min_wait_s=0.35,
                            fallback_sleep_s=0.80,
                        )
                        if fresh_q is not None and self.game_logic.phase(fresh_q) == "deploy":
                            screen = fresh_q
                            q_icon = found_q or self.game_logic.reader.quest_icon(screen)
                    if q_icon:
                        self._last_quest_ts = time.time()
                        if self.claim_quest_reward(screen):
                            self._deploy_played = False
                            # If a big HP drop (e.g. 7 -> 1 HP) unlocked 2 quest
                            # tiers at once, clear throttle so Tier 3 is claimed
                            # immediately on the very next frame!
                            st = self.game_logic.run_state
                            if (
                                self.game_logic.planner.ruler.id == "royale_king"
                                and len(st.rewards_taken) < min(3, (10 - st.current_hp) // 3)
                            ):
                                self._last_quest_ts = 0.0
                            continue
                    elif len(self.game_logic.run_state.rewards_taken) < expected_q:
                        # Keep throttle cleared so the very next deploy tick retries immediately
                        self._last_quest_ts = 0.0

                # Re-enter deploy if orbs/quest just granted extra elixir after
                # our first pass finished.
                should_play = not self._deploy_played
                if not should_play and self._deploy_done_elixir is not None:
                    cur_elixir = self.image_processor.read_elixir(
                        screen, list(ELIXIR_RECT), force=True
                    )
                    if cur_elixir is not None and (
                        cur_elixir > self._deploy_done_elixir or collected > 0
                    ):
                        should_play = True

                if should_play:
                    if collected > 0:
                        # Refresh screenshot so orb elixir is reflected immediately
                        time.sleep(0.15)
                        screen = self.adb.screenshot()
                    # Guard against post-reconnect / match-ending transition frames where
                    # the faint deploy label matches while the elixir HUD is absent:
                    # avoid hammering play()/BoardManager with elixir=None and check end buttons!
                    ip_check = getattr(self, "image_processor", None)
                    if (
                        ip_check is not None
                        and ip_check.read_elixir(screen, list(ELIXIR_RECT), force=True) is None
                    ):
                        stop_here = (
                            match_started
                            and max_matches is not None
                            and (matches_done + 1) >= max_matches
                        )
                        end_res = self.handle_end_screen(screen, stop_on_rematch=stop_here)
                        if end_res == "finished":
                            matches_done += 1
                            logger.info(f"[BOT] completed {matches_done}/{max_matches} match(es), stopping")
                            break
                        if end_res == "rematch":
                            if match_started:
                                matches_done += 1
                                match_started = False
                                if max_matches is not None:
                                    logger.info(f"[BOT] completed match {matches_done}/{max_matches}")
                                    if matches_done >= max_matches:
                                        logger.info(
                                            f"[BOT] completed {matches_done}/{max_matches} match(es), stopping"
                                        )
                                        break
                            last_search = time.time()
                            self._idle_non_match_since = None
                            continue
                        if end_res:
                            last_search = time.time()
                            self._idle_non_match_since = None
                            continue
                        time.sleep(0.5)
                        continue
                    # Scout our next opponent once per round (R4+) while plenty
                    # of deploy time remains -> feeds counter-positioning & All-In!
                    bm = self.game_logic.planner.board_manager
                    st = self.game_logic.run_state
                    if bm is not None and st.round_num >= 4 and st.scouted_round != st.round_num:
                        pt = getattr(self.game_logic.planner, "pool_tracker", None)
                        if bm.scout_next_opponent(screen, st, pool_tracker=pt) is not None:
                            screen = self.adb.screenshot()
                            self.collect_orbs(screen)
                    summary = self.handle_deploy_phase(screen)
                    if (
                        summary
                        and summary.get("elixir") is not None
                        and summary.get("reason") not in ("no_cards", "tap_ignored", "no_elixir")
                    ):
                        # Post-board shop re-entry: if play() paused early for BoardManager
                        # with >= 5 elixir left and >= 25% of the deploy timer still remaining,
                        # let the next loop immediately spend that elixir instead of locking!
                        reopen_shop = False
                        if (
                            summary.get("reason") == "time_budget_for_board"
                            and summary.get("elixir", 0) >= 5
                            and hasattr(self.game_logic.reader, "deploy_time_ratio")
                        ):
                            fresh_re = self.adb.screenshot()
                            tr_re = (
                                self.game_logic.reader.deploy_time_ratio(fresh_re)
                                if fresh_re is not None
                                else None
                            )
                            if tr_re is not None and tr_re >= 0.25:
                                reopen_shop = True
                                logger.info(
                                    f"[DEPLOY] post-board re-entry unlocked "
                                    f"(elixir={summary['elixir']}, t_ratio={tr_re:.2f})"
                                )
                        if not reopen_shop:
                            self._deploy_played = True
                            self._deploy_done_elixir = summary["elixir"]

                time.sleep(DEPLOY_WAIT)

            elif phase == "battle":
                match_started = True
                self._idle_non_match_since = None
                self._emit_progress(matches_done, max_matches, "battle")
                self._last_phase = "battle"
                self._deploy_played = False
                self._deploy_done_elixir = None
                # Stay responsive for elixir orbs all battle long (no 8s
                # blocking board scan that steals deploy time), and opportunistically
                # buy safe merges / free Spear Goblin cycles from the live shop.
                orbs_got = self.collect_orbs(screen, is_battle=True)
                if orbs_got > 0:
                    time.sleep(0.12)
                    fresh_b = self.adb.screenshot()
                    if fresh_b is not None and self.game_logic.phase(fresh_b) == "battle":
                        screen = fresh_b
                self.battle_shop_cycle(screen)
                time.sleep(BATTLE_POLL_WAIT)

            else:
                # Lobby, results, or transition screen
                self._emit_progress(matches_done, max_matches, "lobby")
                stop_here = (
                    match_started
                    and max_matches is not None
                    and (matches_done + 1) >= max_matches
                )
                end_res = self.handle_end_screen(screen, stop_on_rematch=stop_here)
                if end_res == "finished":
                    matches_done += 1
                    logger.info(f"[BOT] completed {matches_done}/{max_matches} match(es), stopping")
                    break
                if end_res == "rematch":
                    if match_started:
                        matches_done += 1
                        match_started = False
                        if max_matches is not None:
                            logger.info(f"[BOT] completed match {matches_done}/{max_matches}")
                            if matches_done >= max_matches:
                                logger.info(f"[BOT] completed {matches_done}/{max_matches} match(es), stopping")
                                break
                    last_search = time.time()
                    self._idle_non_match_since = None
                    continue
                if end_res:
                    last_search = time.time()
                    self._idle_non_match_since = None
                    continue
                if auto_search and time.time() - last_search >= SEARCH_RETRY_SECONDS:
                    if self.search_match(screen):
                        last_search = time.time()
                        self._idle_non_match_since = None
                        continue
                # Auto-dismiss Lucky Drop chests / daily reward overlays blocking the lobby:
                # wait >= 16s outside match AND >= 20s after tapping Batalla/rematch so
                # matchmaking never triggers a stray tap that dismisses the R1 modifier banner!
                if auto_search:
                    now_idle = time.time()
                    if self._idle_non_match_since is None:
                        self._idle_non_match_since = now_idle
                    elif (
                        now_idle - self._idle_non_match_since >= 16.0
                        and now_idle - last_search >= 20.0
                        and now_idle - self._last_dismiss_tap_ts >= 1.6
                    ):
                        self._last_dismiss_tap_ts = now_idle
                        self._lobby_idle_taps = getattr(self, "_lobby_idle_taps", 0) + 1
                        logger.info(
                            "[LOBBY] idle outside match/Batalla (>=16s) -> tapping (450, 820) to open chest / dismiss overlay"
                        )
                        rec = getattr(self, "flight_recorder", None)
                        if rec is not None and match_started and (self._lobby_idle_taps % 5 == 1):
                            rec.record_anomaly_frame(
                                screen,
                                self.game_logic.run_state,
                                "lobby_idle",
                                f"tap #{self._lobby_idle_taps} while match_started=True",
                                reader=self.game_logic.reader,
                            )
                        self.adb.tap(450, 820)
                time.sleep(1.0)


    @staticmethod
    def _normalize_observe_frame(screen):
        """Resize native portrait screenshots in RAM to 900x1600 without touching `wm size`."""
        if screen is None or not hasattr(screen, "shape") or len(screen.shape) < 2:
            return screen
        h, w = screen.shape[:2]
        if (w, h) == (900, 1600):
            return screen
        if w > 0 and h > 0:
            return cv2.resize(screen, (900, 1600), interpolation=cv2.INTER_AREA)
        return screen

    @staticmethod
    def _hydrate_observe_state(state, perc, hp=None, all_hps=None):
        """Read-only RunState hydration strictly for `--observe` (never mutates live grounding)."""
        board_entries = (perc or {}).get("board") or []
        bench_entries = (perc or {}).get("bench") or []
        if board_entries or bench_entries:
            star_to_copies = {1: 1, 2: 2, 3: 4, 4: 8}
            new_copies = {}
            new_board_map = {}
            for u in board_entries:
                nm = u.get("name")
                if not nm:
                    continue
                st = int(u.get("star") or 1)
                new_copies[nm] = new_copies.get(nm, 0) + star_to_copies.get(st, 1)
                r, c = u.get("row"), u.get("col")
                if r is not None and c is not None:
                    new_board_map[(int(r), int(c))] = nm
            for u in bench_entries:
                nm = u.get("name")
                if not nm:
                    continue
                st = int(u.get("star") or 1)
                new_copies[nm] = new_copies.get(nm, 0) + star_to_copies.get(st, 1)
            if new_copies:
                state.copies = new_copies
            if new_board_map:
                state.board_map = new_board_map
        if hp is not None:
            state.current_hp = int(hp)
        if all_hps:
            state.lobby_hps = list(all_hps)

    def observe(self, duration=None, poll_s=0.8):
        """Read-only live AI Coach mode (`--observe`): perceives and recommends with ZERO inputs."""
        if not self.adb.connect():
            logger.error("[OBSERVE] Failed to connect to ADB device")
            return
        logger.info("[OBSERVE] Read-only shadow mode active (0 taps, 0 swipes, native resolution)")
        start = time.time()
        last_sig = None
        reader = self.game_logic.reader
        planner = self.game_logic.planner
        state = self.game_logic.run_state
        ruler_id = (
            getattr(getattr(self.game_logic, "ruler", None), "id", None)
            or getattr(getattr(state, "ruler", None), "id", None)
            or "royale_king"
        )

        try:
            from config.unit_roles import troop_role
        except Exception:
            troop_role = None

        try:
            from core.tournament_value_net import encode_tournament_state, get_shared_value_net
            value_net = get_shared_value_net()
        except Exception:
            encode_tournament_state = None
            value_net = None

        try:
            while duration is None or (time.time() - start) < duration:
                if self._stop_requested():
                    logger.info("[OBSERVE] stop signal received, exiting")
                    break
                raw_screen = self.adb.screenshot()
                if raw_screen is None:
                    time.sleep(poll_s)
                    continue
                screen = self._normalize_observe_frame(raw_screen)
                phase = self.game_logic.phase(screen) or "unknown"
                elx = self.image_processor.read_elixir(screen, list(ELIXIR_RECT), force=True)
                hp = reader.player_hp(screen) if hasattr(reader, "player_hp") else None
                all_hps = reader.all_players_hp(screen) if hasattr(reader, "all_players_hp") else None

                if phase == "deploy":
                    if self._last_phase == "battle":
                        self.game_logic.on_new_round()
                        state = self.game_logic.run_state
                    self._last_phase = "deploy"
                    cards = reader.shop_cards(screen)
                    bu = reader.board_units(screen)
                    be = reader.bench_units_detected(screen)
                    perc = (
                        reader.perception.perceive_own(screen, reader)
                        if getattr(reader, "perception", None) and reader.perception.enabled
                        else {"board": [], "bench": []}
                    )
                    self._hydrate_observe_state(state, perc, hp=hp, all_hps=all_hps)

                    rec_choice, rec_tag = (
                        planner.choose_action(cards, elx if elx is not None else 0, state)
                        if cards and elx is not None
                        else (None, "no_shop")
                    )
                    rec_str = (
                        f"BUY {rec_choice.name}({rec_choice.cost}) [{rec_tag}]"
                        if rec_choice is not None
                        else f"HOLD ({rec_tag})"
                    )
                    shop_str = [(c.name, c.cost, "M" if c.is_merge else "") for c in cards]

                    placement_tip = None
                    if troop_role is not None:
                        for (r_idx, c_idx), nm in (state.board_map or {}).items():
                            if r_idx <= 1 and troop_role(nm) == "back":
                                placement_tip = f"Recule {nm} (ligne {r_idx + 1} -> ligne 4)"
                                break

                    expected_trophies = None
                    if value_net is not None and value_net.ready and encode_tournament_state is not None:
                        try:
                            s_vec = encode_tournament_state(
                                round_num=max(1, int(state.round_num)),
                                team_cap=min(7, max(2, int(state.round_num) + 1)),
                                hp=int(hp if hp is not None else state.current_hp),
                                lobby_hps=all_hps or [int(hp if hp is not None else 10), 10, 10, 10],
                                elixir=int(elx if elx is not None else 0),
                                copies=state.copies or {},
                                ruler_id=ruler_id,
                                modifier=getattr(state, "modifier", "none") or "none",
                                is_post_deploy=False,
                            )
                            _, ev_t = value_net.predict(s_vec)
                            expected_trophies = round(float(ev_t), 2)
                        except Exception:
                            expected_trophies = None

                    sig = (phase, state.round_num, hp, elx, tuple(shop_str), len(bu), len(be), rec_str, placement_tip)
                    if sig != last_sig:
                        last_sig = sig
                        b_cov = f"{len(perc.get('board', []))}/{len(bu)}"
                        bn_cov = f"{len(perc.get('bench', []))}/{len(be)}"
                        logger.info(
                            f"[OBSERVE] R{state.round_num} deploy | HP={hp} ELX={elx} | "
                            f"ONNX board={b_cov} bench={bn_cov} | shop={shop_str} -> {rec_str}"
                        )
                        payload = {
                            "phase": "deploy",
                            "round": int(state.round_num),
                            "hp": hp,
                            "all_hps": list(all_hps) if all_hps else [],
                            "elixir": elx,
                            "ruler": ruler_id,
                            "recommendation": rec_str,
                            "rec_action": "buy" if rec_choice is not None else "hold",
                            "rec_unit": rec_choice.name if rec_choice is not None else None,
                            "rec_tag": rec_tag,
                            "placement_tip": placement_tip,
                            "expected_trophies": expected_trophies,
                            "shop": [
                                {
                                    "name": c.name,
                                    "cost": int(c.cost),
                                    "is_merge": bool(c.is_merge),
                                    "recommended": bool(rec_choice is not None and rec_choice.name == c.name),
                                }
                                for c in cards
                            ],
                            "board_units": [
                                {
                                    "name": u.get("name"),
                                    "star": int(u.get("star") or 1),
                                    "row": u.get("row"),
                                    "col": u.get("col"),
                                }
                                for u in (perc.get("board") or [])
                            ],
                            "bench_count": len(be),
                            "board_count": len(bu),
                        }
                        logger.info("[OBSERVE_JSON] " + json.dumps(payload, separators=(",", ":")))
                elif phase == "battle":
                    self._last_phase = "battle"
                    sig = (phase, state.round_num, hp, elx)
                    if sig != last_sig:
                        last_sig = sig
                        logger.info(f"[OBSERVE] R{state.round_num} battle | HP={hp} ELX={elx}")
                        payload = {
                            "phase": "battle",
                            "round": int(state.round_num),
                            "hp": hp,
                            "all_hps": list(all_hps) if all_hps else [],
                            "elixir": elx,
                            "ruler": ruler_id,
                            "recommendation": "Combat en cours",
                            "rec_action": "wait",
                            "rec_unit": None,
                            "rec_tag": "battle",
                            "placement_tip": None,
                            "expected_trophies": None,
                            "shop": [],
                            "board_units": [],
                            "bench_count": 0,
                            "board_count": len(state.board_map or {}),
                        }
                        logger.info("[OBSERVE_JSON] " + json.dumps(payload, separators=(",", ":")))
                else:
                    sig = (phase,)
                    if sig != last_sig:
                        last_sig = sig
                        logger.info(f"[OBSERVE] phase={phase}")
                time.sleep(max(0.2, float(poll_s)))
        except KeyboardInterrupt:
            logger.info("[OBSERVE] interrupted by user")


def main():
    parser = argparse.ArgumentParser(description="Headless Merge Tactics bot")
    parser.add_argument("--no-search", action="store_true",
                        help="do not press Batalla; only play a match already started")
    parser.add_argument("--duration", type=float, default=None,
                        help="stop after this many seconds")
    parser.add_argument("--matches", type=int, default=None,
                        help="stop automatically after this many matches finish")
    parser.add_argument(
        "--ruler",
        choices=sorted(RULERS),
        default=DEFAULT_RULER,
        help=f"ruler strategy profile (default: {DEFAULT_RULER})",
    )
    parser.add_argument(
        "--planner",
        choices=PLANNER_MODES,
        default=DEFAULT_PLANNER_MODE,
        help=f"deploy decision planner for A/B testing (default: {DEFAULT_PLANNER_MODE})",
    )
    parser.add_argument(
        "--transport",
        choices=TRANSPORT_MODES,
        default=DEFAULT_TRANSPORT_MODE,
        help=f"Android capture/input backend (default: {DEFAULT_TRANSPORT_MODE})",
    )
    parser.add_argument(
        "--collect-dataset",
        action="store_true",
        help="Auto-save SIFT-verified 96x96 sprite crops and YOLO labels into dataset/",
    )
    parser.add_argument(
        "--no-record",
        action="store_true",
        help="Disable visual FlightRecorder snapshots under logs/flight_recorder/",
    )
    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Record continuous MP4 video of the live scrcpy stream into logs/recordings/",
    )
    parser.add_argument(
        "--observe",
        action="store_true",
        help="Read-only shadow mode: inspect live frames and log planner decisions with ZERO taps/swipes",
    )
    args = parser.parse_args()

    bot = MergeTacticsBot(
        ruler_id=args.ruler,
        planner_mode=args.planner,
        transport_mode=args.transport,
        collect_dataset=args.collect_dataset,
        record_flight=(False if args.observe else (not args.no_record)),
    )
    if args.record_video and hasattr(bot.adb, "start_recording"):
        vid_path = os.path.join("logs", "recordings", f"session_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
        bot.adb.start_recording(vid_path, fps=4.0, size=(450, 800))
    try:
        if args.observe:
            bot.observe(duration=args.duration)
        else:
            bot.run(
                auto_search=not args.no_search,
                duration=args.duration,
                max_matches=args.matches,
            )
    except KeyboardInterrupt:
        logger.info("[BOT] interrupted by user")
    finally:
        bot._log_match_summary()
        if hasattr(bot, "flight_recorder") and bot.flight_recorder is not None:
            bot.flight_recorder.close()
        if hasattr(bot, "async_runner") and bot.async_runner is not None:
            bot.async_runner.close()
        if hasattr(bot.adb, "close"):
            bot.adb.close()


if __name__ == "__main__":
    main()
