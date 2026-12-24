"""
Self-healing unattended overnight runner for Merge Tactics Bot.

Runs `bot.py --collect-dataset` continuously on the connected Android tablet until
battery reaches `--min-battery` (default 5%) or ADB disconnects permanently.
Features:
- Keeps screen awake (`svc power stayon usb`) and resolution at `900x1600`.
- Always restores `wm size reset` and `svc power stayon false` on exit.
- Auto-recovers from network disconnects (`Conexión perdida -> Reintentar`),
  Wi-Fi drops (`svc wifi disable/enable`), Watchdog stalls, or app crashes
  (`com.supercell.clashroyale` relaunch).
- Logs every battery sample and recovery event to `logs/overnight_events.jsonl`
  and writes exact session baseline metadata to `logs/overnight_session.json`.
"""

import argparse
import atexit
import json
import os
import re
import signal
import subprocess
import sys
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


def read_battery_level(adb):
    rc, out = _adb_out(adb, "shell", "dumpsys", "battery", timeout=8)
    if rc != 0:
        return None
    m = re.search(r"level:\s*(\d+)", out)
    return int(m.group(1)) if m else None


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


def recover_tablet(adb, hard_restart=False):
    """Attempt to recover from network popup, Wi-Fi drop, screen sleep, or app crash."""
    _log_event("recovery_start", hard_restart=hard_restart)
    # 1. Wake screen & keep awake on USB
    _adb_out(adb, "shell", "svc", "power", "stayon", "usb")
    _adb_out(adb, "shell", "input", "keyevent", "224")  # KEYCODE_WAKEUP
    _adb_out(adb, "shell", "wm", "size", TARGET_SIZE)
    time.sleep(1.0)

    # 2. Capture diagnostic frame before acting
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

    # 3. Check for 'Conexión perdida / Reintentar' popup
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

    # 4. Ensure Wi-Fi is enabled (and cycle on hard_restart)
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
        # Tap Reintentar fallback area once in case a variant popup is open, then pause
        time.sleep(3.0)


def main():
    parser = argparse.ArgumentParser(description="Self-healing overnight Merge Tactics runner")
    parser.add_argument("--min-battery", type=int, default=5, help="Stop cleanly when battery <= N%% (default: 5)")
    parser.add_argument("--max-hours", type=float, default=8.0, help="Hard safety duration cap in hours (default: 8.0)")
    parser.add_argument("--poll-seconds", type=int, default=45, help="Battery/health check interval (default: 45s)")
    parser.add_argument("--no-collect", action="store_true", help="Disable --collect-dataset")
    args = parser.parse_args()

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
        _adb_out(adb, "shell", "svc", "power", "stayon", "false")
        _log_event("cleanup_complete", battery=read_battery_level(adb))

    atexit.register(cleanup)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, lambda *a: (cleanup(), sys.exit(0)))

    start_batt = read_battery_level(adb)
    matches_path = os.path.join(ROOT, "logs", "matches.log")
    rounds_path = os.path.join(ROOT, "logs", "rounds.jsonl")
    base_matches = count_lines(matches_path)
    base_rounds = count_lines(rounds_path)

    meta = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "start_epoch": round(time.time(), 1),
        "serial": adb.serial,
        "start_battery": start_batt,
        "min_battery": args.min_battery,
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
        min_battery=args.min_battery,
        baseline_matches=base_matches,
        baseline_rounds=base_rounds,
    )

    # Set stayon + 900x1600 resolution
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
            batt = read_battery_level(adb)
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

            cmd = [sys.executable, "-u", os.path.join(ROOT, "bot.py")]
            if not args.no_collect:
                cmd.append("--collect-dataset")

            restarts += 1
            _log_event(
                "launch_bot",
                attempt=restarts,
                battery=batt,
                matches_so_far=count_lines(matches_path) - base_matches,
            )

            with open(BOT_OUT_LOG, "a", encoding="utf-8", errors="replace") as out_f:
                out_f.write(f"\n=== OVERNIGHT ATTEMPT #{restarts} @ {time.strftime('%Y-%m-%d %H:%M:%S')} (batt={batt}%) ===\n")
                out_f.flush()
                proc = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=env,
                    stdout=out_f,
                    stderr=subprocess.STDOUT,
                )
                active_proc[0] = proc

                stop_reason = None
                last_batt_log = time.time()
                while proc.poll() is None:
                    time.sleep(min(10.0, args.poll_seconds))
                    if time.time() >= deadline:
                        stop_reason = "max_hours"
                        break
                    if time.time() - last_batt_log >= args.poll_seconds:
                        last_batt_log = time.time()
                        b_now = read_battery_level(adb)
                        m_now = count_lines(matches_path) - base_matches
                        _log_event("heartbeat", battery=b_now, matches_done=m_now)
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

                if stop_reason is not None:
                    _log_event("stopping_bot", reason=stop_reason)
                    proc.terminate()
                    try:
                        proc.wait(timeout=10)
                    except Exception:
                        proc.kill()
                    active_proc[0] = None
                    break

                rc = proc.returncode
                active_proc[0] = None

            # Bot exited on its own (Watchdog stale_round / crash / reconnect failure)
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

            batt_post = read_battery_level(adb)
            if batt_post is not None and batt_post <= args.min_battery:
                _log_event("stop_low_battery_post_exit", battery=batt_post)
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
        end_meta = dict(meta)
        end_meta.update({
            "ended_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "end_epoch": round(time.time(), 1),
            "end_battery": read_battery_level(adb),
            "total_matches_added": count_lines(matches_path) - base_matches,
            "total_rounds_added": count_lines(rounds_path) - base_rounds,
            "bot_attempts": restarts,
        })
        with open(SESSION_META, "w", encoding="utf-8") as f:
            json.dump(end_meta, f, indent=2)
        _log_event("session_end", **{k: end_meta[k] for k in ("end_battery", "total_matches_added", "total_rounds_added", "bot_attempts")})


if __name__ == "__main__":
    main()
