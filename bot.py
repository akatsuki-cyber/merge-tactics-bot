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
from core.scrcpy_controller import ScrcpyController
from core.image_processing import ImageProcessor
from core.dataset_collector import AutoDatasetCollector
from core.game_logic import DEFAULT_PLANNER_MODE, PLANNER_MODES, GameLogic
from core.ui_wait import wait_for_frame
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
    SELL_BUTTON,
    SELL_THRESHOLD,
    UNKNOWN_REWARD_DIR,
)
from config.constants import ERROR_DELAY
from config.modifiers import get_modifier
from config.quest_rewards import choose_ids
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

# Center of the bottom-right elixir drop badge (flying orbs travel here after tap)
ELIXIR_BADGE_CENTER = (
    (ELIXIR_RECT[0] + ELIXIR_RECT[2]) // 2,
    (ELIXIR_RECT[1] + ELIXIR_RECT[3]) // 2,
)


TRANSPORT_MODES = ("auto", "scrcpy", "adb")
DEFAULT_TRANSPORT_MODE = "auto"


class MergeTacticsBot:
    def __init__(
        self,
        ruler_id=DEFAULT_RULER,
        planner_mode=DEFAULT_PLANNER_MODE,
        transport_mode=DEFAULT_TRANSPORT_MODE,
        collect_dataset=False,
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
        self.image_processor = ImageProcessor()
        self.game_logic = GameLogic(
            self.adb,
            self.image_processor,
            ruler_id=ruler_id,
            planner_mode=planner_mode,
            dataset_collector=self.dataset_collector if collect_dataset else None,
        )
        self.last_elixir_value = 0
        self._deploy_played = False
        self._deploy_done_elixir = None
        self._last_phase = None
        self._last_deploy_ts = 0.0
        self._last_scan = 0.0
        self._last_quest_ts = 0.0
        self._last_reward_claimed_ts = 0.0
        self._last_reward_sig = None
        self._summary_logged = False
        self._pending_round_record = None
        self._modifier_captured_match = None
        self.watchdog = BotWatchdog()
        self._orb_taps = []
        self._orb_spot_hits = []
        self._orb_static_blacklist = []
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

    def search_match(self, screen):
        """Press the lobby 'Batalla' button to start a match"""
        pos = self.image_processor.find_template(screen, SEARCH_BUTTON, SEARCH_THRESHOLD)
        if not pos:
            return False
        logger.info(f"[SEARCH] pressing Batalla at {pos}")
        self.adb.tap(*pos)
        self._deploy_played = False
        self._deploy_done_elixir = None
        self._last_phase = None
        self._last_deploy_ts = 0.0
        self._summary_logged = False
        self._last_reward_claimed_ts = 0.0
        self._last_reward_sig = None
        self._orb_spot_hits = []
        self._orb_static_blacklist = []
        self.game_logic.start_run()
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
            if crop.size == 0:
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
                if f is None or not self.game_logic.reader.reward_panel_open(f):
                    return False
                opts = self.game_logic.reader.reward_options(f)
                known_now = sum(1 for o in opts if o is not None)
                if known_now > best_box[2]:
                    best_box[0], best_box[1], best_box[2] = f, opts, known_now
                return known_now >= len(opts) and len(opts) > 0

            wait_for_frame(
                self.adb,
                _icons_settled,
                timeout_s=0.60,
                poll_s=0.07,
                min_wait_s=0.12,
                fallback_sleep_s=0.28,
            )
            screen, options = best_box[0], best_box[1]
        self.save_unknown_rewards(screen, options)
        state = self.game_logic.run_state
        reward_sig = (state.round_num, tuple(options))
        is_duplicate_panel = (
            self._last_reward_sig == reward_sig
            and (time.time() - self._last_reward_claimed_ts) < 4.0
        )
        tier = min(3, len(state.rewards_taken) + 1)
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
            # When a heavy HP drop unlocks T1 & T2 simultaneously, claiming T1
            # transitions directly into T2's panel without closing in between!
            new_opts = tuple(self.game_logic.reader.reward_options(f))
            if new_opts != options_before and any(o is not None for o in new_opts):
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
        elif best and best.startswith("troop_copy:") and len(state.rewards_taken) < 3:
            troop = best.split(":", 1)[1]
            gain = 1 if tier == 1 else (2 if tier == 2 else 4)
            state.copies[troop] = state.copies.get(troop, 0) + gain
            logger.info(
                f"[QUEST] +{gain} copies of {troop} tracked ({state.star(troop)}*)"
            )
        state.rewards_taken.append(best or "unknown")
        return best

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
            if final_place in (2, 3, 4) and rec.get("result") == "win":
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
        self._summary_logged = True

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
                self._deploy_played = False
                self._deploy_done_elixir = None
                self._last_phase = None
                self._summary_logged = False
                self._last_reward_claimed_ts = 0.0
                self._last_reward_sig = None
                self._orb_spot_hits = []
                self._orb_static_blacklist = []
                self.game_logic.start_run()
                time.sleep(0.8)
                return "rematch"
            time.sleep(0.8)
            return True
        return False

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

        summary = self.game_logic.deploy_phase(screen, orb_collector=self.collect_orbs)
        if summary["elixir"] is not None:
            self.last_elixir_value = summary["elixir"]
        if summary.get("reason") != "no_cards":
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

    def run(self, auto_search=True, duration=None, max_matches=None):
        deadline = time.time() + duration if duration else None
        last_search = 0.0
        matches_done = 0
        match_started = False
        logger.info(
            "[BOT] running"
            + (" (auto search)" if auto_search else "")
            + (f" (max {max_matches} match)" if max_matches else "")
        )

        while True:
            if deadline and time.time() >= deadline:
                logger.info("[BOT] duration reached, stopping")
                break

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

            if self.game_logic.reader.reward_panel_open(screen):
                # The panel covers the shop and the elixir badge: take the reward
                # before anything reads the board.
                self.take_reward(screen)
                self._deploy_played = False
                continue

            # Check the tiny top-left phase ROI FIRST (<1ms) to skip expensive
            # full-screen end-button template scans on every active match frame.
            phase = self.game_logic.phase(screen)
            wd_st = self.watchdog.record_frame(
                screen, phase=phase, round_num=self.game_logic.run_state.round_num
            )
            if wd_st.action == "reconnect":
                logger.warning(f"[WATCHDOG] {wd_st.reason}")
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
                if self._last_phase == "battle":
                    hp = self.game_logic.reader.player_hp(screen)
                    self._flush_pending_round(hp_end=hp if hp is not None else self.game_logic.run_state.current_hp)
                    self.game_logic.on_new_round()
                    self._orb_spot_hits = []
                    self._orb_static_blacklist = []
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
                # animation briefly hid the icon on frame 1, retry once after 0.8s
                # so Quest #1 (+3 elixir / equipment) lands right on our R2 pivot!
                if time.time() - self._last_quest_ts > 3.5:
                    q_icon = self.game_logic.reader.quest_icon(screen)
                    if not q_icon and self.game_logic.planner.ruler.id == "royale_king":
                        st = self.game_logic.run_state
                        expected_q = min(3, (10 - st.current_hp) // 3)
                        if len(st.rewards_taken) < expected_q:
                            time.sleep(0.8)
                            fresh_q = self.adb.screenshot()
                            if fresh_q is not None and self.game_logic.phase(fresh_q) == "deploy":
                                screen = fresh_q
                                q_icon = self.game_logic.reader.quest_icon(screen)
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
                        and summary.get("reason") not in ("no_cards", "tap_ignored")
                    ):
                        self._deploy_played = True
                        self._deploy_done_elixir = summary["elixir"]

                time.sleep(DEPLOY_WAIT)

            elif phase == "battle":
                match_started = True
                self._last_phase = "battle"
                self._deploy_played = False
                self._deploy_done_elixir = None
                # Stay responsive for elixir orbs all battle long (no 8s
                # blocking board scan that steals deploy time).
                self.collect_orbs(screen, is_battle=True)
                time.sleep(BATTLE_POLL_WAIT)

            else:
                # Lobby, results, or transition screen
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
                    continue
                if end_res:
                    last_search = time.time()
                    continue
                if auto_search and time.time() - last_search >= SEARCH_RETRY_SECONDS:
                    if self.search_match(screen):
                        last_search = time.time()
                time.sleep(1.0)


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
    args = parser.parse_args()

    bot = MergeTacticsBot(
        ruler_id=args.ruler,
        planner_mode=args.planner,
        transport_mode=args.transport,
        collect_dataset=args.collect_dataset,
    )
    try:
        bot.run(
            auto_search=not args.no_search,
            duration=args.duration,
            max_matches=args.matches,
        )
    except KeyboardInterrupt:
        logger.info("[BOT] interrupted by user")
    finally:
        bot._log_match_summary()
        if hasattr(bot.adb, "close"):
            bot.adb.close()


if __name__ == "__main__":
    main()
