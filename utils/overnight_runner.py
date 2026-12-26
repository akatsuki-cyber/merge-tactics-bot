"""
Self-healing unattended overnight runner for Merge Tactics Bot.

Runs `bot.py` continuously on the connected Android device until battery reaches
`--min-battery`, temperature exceeds `--max-temp`, `--max-hours` elapses,
`logs/.stop` is written by the dashboard, or ADB disconnects permanently.

Features:
- Propagates `--planner`, `--transport`, `--ruler`, `--no-search`, `--no-record`,
  and optional `--collect-dataset` (disabled by default when `--no-collect` is set).
- Tees `bot.py` output to BOTH stdout (for live Tauri dashboard `[PROGRESS]`/`[SUMMARY]`)
  and `logs/overnight_bot.log`.
- Honors cooperative `logs/.stop` and `logs/.pause` flags cleanly.
- Saves and restores original `stay_on_while_plugged_in` and `wm size reset` on exit.
- Auto-recovers from network disconnects (`Conexión perdida -> Reintentar`),
  Wi-Fi drops, Watchdog stalls, or app crashes (`com.supercell.clashroyale` relaunch).
"""

import argparse
import atexit
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time

import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config.board_layout import (
    RETRY_CONNECTION_BUTTON,
    RETRY_CONNECTION_RECT,
    RETRY_CONNECTION_THRESHOLD,
)
from config.paths import ADB_PATH
from core.adb_controller import ADBController

TARGET_SIZE = "900x1600"
CR_PACKAGE = "com.supercell.clashroyale"
EVENTS_LOG = os.path.join(ROOT, "logs", "overnight_events.jsonl")
SESSION_META = os.path.join(ROOT, "logs", "overnight_session.json")
BOT_OUT_LOG = os.path.join(ROOT, "logs", "overnight_bot.log")
STOP_FLAG = os.path.join(ROOT, "logs", ".stop")


def _log_event(kind, **kwargs):
    os.makedirs(os.path.dirname(EVENTS_LOG), exist_ok=True)
    rec = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "epoch": round(time.time(), 1), "event": kind}
    rec.update(kwargs)
    with open(EVENTS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[OVERNIGHT {rec['ts']}] {kind}: {kwargs}", flush=True)


def _adb_out(adb, *args, timeout=8):
    try:
        res = subprocess.run(
            adb._adb_cmd(*args),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        return res.returncode, res.stdout
    except Exception as e:
        return -1, str(e)


def parse_battery_dumpsys(out):
    """Parse `(battery_pct, temp_c)` from `adb shell dumpsys battery` output."""
    if not out:
        return None, None
    m_lvl = re.search(r"level:\s*(\d+)", out)
    m_tmp = re.search(r"temperature:\s*(-?\d+)", out)
    level = int(m_lvl.group(1)) if m_lvl else None
    temp_c = round(int(m_tmp.group(1)) / 10.0, 1) if m_tmp else None
    return level, temp_c


def read_battery_health(adb):
    rc, out = _adb_out(adb, "shell", "dumpsys", "battery", timeout=8)
    if rc != 0:
        return None, None
    return parse_battery_dumpsys(out)


def read_battery_level(adb):
    level, _ = read_battery_health(adb)
    return level


def query_stayon(adb):
    rc, out = _adb_out(adb, "shell", "settings", "get", "global", "stay_on_while_plugged_in", timeout=8)
    if rc == 0:
        val = (out or "").strip()
        if val.isdigit():
            return val
    return None


def restore_stayon(adb, prev_stayon):
    if prev_stayon is not None:
        _adb_out(adb, "shell", "settings", "put", "global", "stay_on_while_plugged_in", prev_stayon)
    else:
        _adb_out(adb, "shell", "svc", "power", "stayon", "false")


def count_lines(path):
    if not os.path.isfile(path):
        return 0
    with open(path, encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f)


def is_cr_foreground(adb):
    rc, out = _adb_out(adb, "shell", "dumpsys", "window", timeout=8)
    if rc != 0:
        return False
    return CR_PACKAGE in out


def build_bot_command(args, python_exe=None, bot_script=None):
    """Build the child `bot.py` command with all propagated CLI strategy flags."""
    py = python_exe or sys.executable
    script = bot_script or os.path.join(ROOT, "bot.py")
    cmd = [
        py,
        "-u",
        script,
        "--planner",
        args.planner,
        "--transport",
        args.transport,
        "--ruler",
        args.ruler,
    ]
    if args.no_search:
        cmd.append("--no-search")
    if args.no_record:
        cmd.append("--no-record")
    if not args.no_collect:
        cmd.append("--collect-dataset")
    return cmd


def stop_requested(stop_flag=STOP_FLAG):
    return os.path.exists(stop_flag)


def recover_tablet(adb, hard_restart=False):
    """Attempt to recover from network popup, Wi-Fi drop, screen sleep, or app crash."""
    _log_event("recovery_start", hard_restart=hard_restart)
    _adb_out(adb, "shell", "svc", "power", "stayon", "usb")
    _adb_out(adb, "shell", "input", "keyevent", "224")  # KEYCODE_WAKEUP
    _adb_out(adb, "shell", "wm", "size", TARGET_SIZE)
    time.sleep(1.0)

    shot = None
    try:
        shot = adb.screenshot()
        if shot is not None:
            os.makedirs(os.path.join(ROOT, "debug_images"), exist_ok=True)
            path = os.path.join(ROOT, "debug_images", f"overnight_recovery_{int(time.time())}.png")
            cv2.imwrite(path, shot)
            _log_event("recovery_snapshot", path=path, shape=list(shot.shape))
    except Exception as e:
        _log_event("recovery_screenshot_error", error=str(e))

    if shot is not None and os.path.isfile(os.path.join(ROOT, RETRY_CONNECTION_BUTTON)):
        tpl = cv2.imread(os.path.join(ROOT, RETRY_CONNECTION_BUTTON))
        x0, y0, x1, y1 = RETRY_CONNECTION_RECT
        if shot.shape[0] >= y1 and shot.shape[1] >= x1 and tpl is not None:
            roi = shot[y0:y1, x0:x1]
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, sc, _, loc = cv2.minMaxLoc(res)
            if sc >= RETRY_CONNECTION_THRESHOLD:
                cx = x0 + loc[0] + tpl.shape[1] // 2
                cy = y0 + loc[1] + tpl.shape[0] // 2
                _log_event("recovery_tap_reintentar", score=round(float(sc), 3), pos=[cx, cy])
                if hard_restart:
                    _adb_out(adb, "shell", "svc", "wifi", "disable")
                    time.sleep(2.5)
                    _adb_out(adb, "shell", "svc", "wifi", "enable")
                    time.sleep(7.0)
                adb.tap(cx, cy)
                time.sleep(6.0)
                return

    if hard_restart:
        _log_event("recovery_wifi_cycle_and_app_restart")
        _adb_out(adb, "shell", "svc", "wifi", "disable")
        time.sleep(2.5)
        _adb_out(adb, "shell", "svc", "wifi", "enable")
        time.sleep(7.0)
        _adb_out(adb, "shell", "am", "force-stop", CR_PACKAGE)
        time.sleep(2.0)
        _adb_out(
            adb,
            "shell",
            "monkey",
            "-p",
            CR_PACKAGE,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        )
        time.sleep(16.0)
        return

    _adb_out(adb, "shell", "svc", "wifi", "enable")
    if not is_cr_foreground(adb):
        _log_event("recovery_relaunch_clash_royale")
        _adb_out(
            adb,
            "shell",
            "monkey",
            "-p",
            CR_PACKAGE,
            "-c",
            "android.intent.category.LAUNCHER",
            "1",
        )
        time.sleep(15.0)
    else:
        time.sleep(3.0)


def _tee_stream(pipe, log_file):
    try:
        for line in iter(pipe.readline, ""):
            if not line:
                break
            try:
                log_file.write(line)
                log_file.flush()
            except Exception:
                pass
            try:
                sys.stdout.write(line)
                sys.stdout.flush()
            except Exception:
                pass
    finally:
        try:
            pipe.close()
        except Exception:
            pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Self-healing overnight Merge Tactics runner")
    parser.add_argument("--min-battery", type=int, default=15, help="Stop cleanly when battery <= N%% (default: 15)")
    parser.add_argument("--max-temp", type=float, default=43.0, help="Stop cleanly when battery temp >= N C (default: 43.0)")
    parser.add_argument("--max-hours", type=float, default=6.0, help="Hard safety duration cap in hours (default: 6.0)")
    parser.add_argument("--poll-seconds", type=int, default=30, help="Battery/health check interval (default: 30s)")
    parser.add_argument("--planner", default="expectimax", choices=["expectimax", "search", "greedy"])
    parser.add_argument("--transport", default="auto", choices=["auto", "scrcpy", "adb"])
    parser.add_argument("--ruler", default="royale_king")
    parser.add_argument("--no-search", action="store_true", help="Pass --no-search to bot.py")
    parser.add_argument("--no-record", action="store_true", help="Pass --no-record to bot.py")
    parser.add_argument("--no-collect", action="store_true", help="Disable --collect-dataset")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    os.chdir(ROOT)
    adb = None
    for _ in range(5):
        adb = ADBController(ADB_PATH)
        if adb.serial:
            break
        time.sleep(2.0)
    if not adb or not adb.serial:
        print("[ERREUR] Aucun appareil Android detecte via ADB.", flush=True)
        sys.exit(1)

    restored = False
    active_proc = [None]
    prev_stayon = query_stayon(adb)

    def cleanup(*_args):
        nonlocal restored
        if restored:
            return
        restored = True
        proc = active_proc[0]
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=8)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        _adb_out(adb, "shell", "wm", "size", "reset")
        restore_stayon(adb, prev_stayon)
        b_end, t_end = read_battery_health(adb)
        _log_event("cleanup_complete", battery=b_end, temp_c=t_end)

    atexit.register(cleanup)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *a: (cleanup(), sys.exit(0)))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *a: (cleanup(), sys.exit(0)))

    start_batt, start_temp = read_battery_health(adb)
    matches_path = os.path.join(ROOT, "logs", "matches.log")
    rounds_path = os.path.join(ROOT, "logs", "rounds.jsonl")
    base_matches = count_lines(matches_path)
    base_rounds = count_lines(rounds_path)

    meta = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "start_epoch": round(time.time(), 1),
        "serial": adb.serial,
        "planner": args.planner,
        "ruler": args.ruler,
        "start_battery": start_batt,
        "start_temp_c": start_temp,
        "min_battery": args.min_battery,
        "max_temp_c": args.max_temp,
        "max_hours": args.max_hours,
        "baseline_matches_lines": base_matches,
        "baseline_rounds_lines": base_rounds,
    }
    os.makedirs(os.path.dirname(SESSION_META), exist_ok=True)
    with open(SESSION_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    _log_event(
        "session_start",
        serial=adb.serial,
        battery=start_batt,
        temp_c=start_temp,
        min_battery=args.min_battery,
        max_temp_c=args.max_temp,
        ruler=args.ruler,
        planner=args.planner,
    )

    _adb_out(adb, "shell", "svc", "power", "stayon", "usb")
    _adb_out(adb, "shell", "wm", "size", TARGET_SIZE)
    time.sleep(2.0)

    deadline = time.time() + args.max_hours * 3600.0
    env = os.environ.copy()
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    restarts = 0
    recent_exits = []
    last_match_count = base_matches
    adb_miss_streak = 0

    try:
        while time.time() < deadline:
            if stop_requested():
                _log_event("stop_signal_received")
                break

            batt, temp_c = read_battery_health(adb)
            if batt is None:
                adb_miss_streak += 1
                _log_event("adb_battery_unavailable", streak=adb_miss_streak)
                if adb_miss_streak >= 4:
                    _log_event("stop_adb_disconnected")
                    break
                time.sleep(15.0)
                continue
            adb_miss_streak = 0

            if batt <= args.min_battery:
                _log_event("stop_low_battery", battery=batt, min_battery=args.min_battery)
                break
            if temp_c is not None and temp_c >= args.max_temp:
                _log_event("stop_high_temperature", temp_c=temp_c, max_temp_c=args.max_temp)
                break

            cmd = build_bot_command(args)

            restarts += 1
            _log_event(
                "launch_bot",
                attempt=restarts,
                battery=batt,
                temp_c=temp_c,
                matches_so_far=count_lines(matches_path) - base_matches,
            )

            with open(BOT_OUT_LOG, "a", encoding="utf-8", errors="replace") as out_f:
                out_f.write(
                    f"\n=== OVERNIGHT ATTEMPT #{restarts} @ {time.strftime('%Y-%m-%d %H:%M:%S')} "
                    f"(batt={batt}%, temp={temp_c}C) ===\n"
                )
                out_f.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                active_proc[0] = proc
                tee_thread = threading.Thread(
                    target=_tee_stream, args=(proc.stdout, out_f), daemon=True
                )
                tee_thread.start()

                stop_reason = None
                last_batt_log = time.time()
                while proc.poll() is None:
                    time.sleep(min(2.0, args.poll_seconds))
                    if stop_requested():
                        stop_reason = "user_stop_signal"
                        break
                    if time.time() >= deadline:
                        stop_reason = "max_hours"
                        break
                    if time.time() - last_batt_log >= args.poll_seconds:
                        last_batt_log = time.time()
                        b_now, t_now = read_battery_health(adb)
                        m_now = count_lines(matches_path) - base_matches
                        _log_event("heartbeat", battery=b_now, temp_c=t_now, matches_done=m_now)
                        if b_now is None:
                            adb_miss_streak += 1
                            if adb_miss_streak >= 3:
                                stop_reason = "adb_lost"
                                break
                        else:
                            adb_miss_streak = 0
                            if b_now <= args.min_battery:
                                stop_reason = f"low_battery({b_now}%)"
                                break
                            if t_now is not None and t_now >= args.max_temp:
                                stop_reason = f"high_temp({t_now}C)"
                                break

                if stop_reason is not None:
                    _log_event("stopping_bot", reason=stop_reason)
                    if stop_reason != "user_stop_signal":
                        proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        proc.kill()
                    tee_thread.join(timeout=2)
                    active_proc[0] = None
                    break

                rc = proc.returncode
                tee_thread.join(timeout=2)
                active_proc[0] = None

            if stop_requested():
                _log_event("stop_signal_post_exit")
                break

            cur_matches = count_lines(matches_path)
            now = time.time()
            recent_exits = [t for t in recent_exits if now - t < 420.0]
            recent_exits.append(now)
            made_progress = cur_matches > last_match_count
            last_match_count = cur_matches

            _log_event(
                "bot_exited",
                returncode=rc,
                matches_done=cur_matches - base_matches,
                recent_exits_7m=len(recent_exits),
                made_progress=made_progress,
            )

            batt_post, temp_post = read_battery_health(adb)
            if batt_post is not None and batt_post <= args.min_battery:
                _log_event("stop_low_battery_post_exit", battery=batt_post)
                break
            if temp_post is not None and temp_post >= args.max_temp:
                _log_event("stop_high_temp_post_exit", temp_c=temp_post)
                break

            hard = (len(recent_exits) >= 2 and not made_progress) or len(recent_exits) >= 3
            recover_tablet(adb, hard_restart=hard)
            if hard:
                recent_exits.clear()
            time.sleep(3.0)

    except KeyboardInterrupt:
        _log_event("interrupted_by_user")
    finally:
        cleanup()
        end_batt, end_temp = read_battery_health(adb)
        end_meta = dict(meta)
        end_meta.update({
            "ended_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "end_epoch": round(time.time(), 1),
            "end_battery": end_batt,
            "end_temp_c": end_temp,
            "total_matches_added": count_lines(matches_path) - base_matches,
            "total_rounds_added": count_lines(rounds_path) - base_rounds,
            "bot_attempts": restarts,
        })
        with open(SESSION_META, "w", encoding="utf-8") as f:
            json.dump(end_meta, f, indent=2)
        _log_event(
            "session_end",
            **{
                k: end_meta[k]
                for k in (
                    "end_battery",
                    "end_temp_c",
                    "total_matches_added",
                    "total_rounds_added",
                    "bot_attempts",
                )
            },
        )


if __name__ == "__main__":
    main()
