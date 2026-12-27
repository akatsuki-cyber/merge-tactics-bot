"""
Asynchronous visual Flight Recorder for autonomous post-match auditing.

Captures lightweight annotated JPEG keyframes (round start/end + anomaly triggers)
and structured `events.jsonl` / `manifest.json` per match under
`logs/flight_recorder/<match_id>/` with automatic disk rotation.

Design constraints:
- Zero blocking on the live game thread (< 1 ms `frame.copy()` + non-blocking enqueue).
- Graceful degradation on non-ndarray mock frames (tests) or saturated queue.
- Automatic retention pruning (`keep_last_matches=20`) so disk stays bounded (~160 MB).
"""

import json
import logging
import os
import queue
import shutil
import threading
import time

import cv2
import numpy as np

from config.board_layout import BENCH_CELLS, PLAYER_HEX_ROWS
from config.unit_roles import troop_role

logger = logging.getLogger(__name__)

DEFAULT_RECORDER_DIR = os.path.join("logs", "flight_recorder")

# Visual overlay BGR colors by role
_ROLE_COLORS = {
    "front": (70, 210, 80),   # green
    "mid": (50, 175, 245),    # orange
    "back": (245, 210, 60),   # cyan
}
_ALERT_RED = (40, 40, 245)
_DRIFT_YELLOW = (40, 235, 245)


def _sanitize_token(text):
    out = []
    for ch in str(text or "evt"):
        if ch.isalnum() or ch in ("_", "-"):
            out.append(ch)
        else:
            out.append("_")
    return "".join(out)[:40] or "evt"


def _render_overlay(frame, meta):
    """Draw a compact, legible HUD + board_map / ONNX overlay onto a copy of `frame`."""
    img = frame.copy()
    h, w = img.shape[:2]
    sx = w / 900.0
    sy = h / 1600.0

    # Top dark translucent banner
    banner_h = max(36, int(round(56 * sy)))
    sub = img[0:banner_h, 0:w]
    dark = np.zeros_like(sub)
    cv2.addWeighted(sub, 0.35, dark, 0.65, 0.0, dst=sub)

    rnd = meta.get("round", 0)
    tag = meta.get("tag", "")
    hp = meta.get("hp")
    elx = meta.get("elixir")
    n_board = meta.get("board_count")
    n_bench = meta.get("bench_count")
    note = meta.get("note", "")

    header = (
        f"R{rnd} [{tag}] HP={hp if hp is not None else '?'} "
        f"ELX={elx if elx is not None else '?'} "
        f"B={n_board if n_board is not None else '?'} "
        f"BN={n_bench if n_bench is not None else '?'}"
    )
    cv2.putText(
        img,
        header[:78],
        (int(10 * sx), int(24 * sy)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.45, 0.56 * sx),
        (245, 245, 245),
        max(1, int(round(1.6 * sx))),
        cv2.LINE_AA,
    )
    if note:
        cv2.putText(
            img,
            str(note)[:88],
            (int(10 * sx), int(47 * sy)),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.40, 0.46 * sx),
            (180, 235, 255),
            1,
            cv2.LINE_AA,
        )

    # Board-map labels on each hex (highlight backline units on row 0-1 in bright RED!)
    board_map = meta.get("board_map") or {}
    copies = meta.get("copies") or {}
    for pos_key, name in board_map.items():
        if isinstance(pos_key, str) and "," in pos_key:
            parts = pos_key.split(",", 1)
            r, c = int(parts[0]), int(parts[1])
        elif isinstance(pos_key, (tuple, list)) and len(pos_key) == 2:
            r, c = int(pos_key[0]), int(pos_key[1])
        else:
            continue
        if not (0 <= r < len(PLAYER_HEX_ROWS) and 0 <= c < len(PLAYER_HEX_ROWS[r])):
            continue
        hx, hy = PLAYER_HEX_ROWS[r][c]
        px, py = int(round(hx * sx)), int(round(hy * sy))
        role = troop_role(name)
        is_ranged_front = (role == "back" and r <= 1)
        color = _ALERT_RED if is_ranged_front else _ROLE_COLORS.get(role, (220, 220, 220))
        cnt = copies.get(name, 1)
        st = 4 if cnt >= 8 else (3 if cnt >= 4 else (2 if cnt >= 2 else 1))
        lbl = f"{name[:10]}({st}*)" + ("!" if is_ranged_front else "")
        cv2.circle(img, (px, py), max(4, int(6 * sx)), color, -1)
        cv2.putText(
            img,
            lbl,
            (max(4, px - int(48 * sx)), max(banner_h + 14, py + int(22 * sy))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.36, 0.42 * sx),
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            lbl,
            (max(4, px - int(48 * sx)), max(banner_h + 14, py + int(22 * sy))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.36, 0.42 * sx),
            color,
            1,
            cv2.LINE_AA,
        )

    # ONNX perceptions on bench & drift annotations on board
    for entry in meta.get("onnx_board") or ():
        r, c = entry.get("row"), entry.get("col")
        nm = entry.get("name")
        conf = entry.get("conf", 0.0)
        if r is None or c is None or not nm:
            continue
        mapped = board_map.get(f"{r},{c}") or board_map.get((r, c))
        if mapped and mapped != nm and conf >= 0.78:
            if 0 <= r < len(PLAYER_HEX_ROWS) and 0 <= c < len(PLAYER_HEX_ROWS[r]):
                hx, hy = PLAYER_HEX_ROWS[r][c]
                px, py = int(round(hx * sx)), int(round(hy * sy))
                cv2.putText(
                    img,
                    f"ONNX:{nm[:8]}({conf:.2f})",
                    (max(4, px - int(50 * sx)), max(banner_h + 14, py - int(18 * sy))),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.34, 0.40 * sx),
                    _DRIFT_YELLOW,
                    1,
                    cv2.LINE_AA,
                )

    for entry in meta.get("onnx_bench") or ():
        idx = entry.get("slot_idx")
        nm = entry.get("name")
        conf = entry.get("conf", 0.0)
        st = entry.get("star", 1)
        if idx is None or not (0 <= idx < len(BENCH_CELLS)) or not nm:
            continue
        bx, by = BENCH_CELLS[idx]
        px, py = int(round(bx * sx)), int(round(by * sy))
        cv2.putText(
            img,
            f"{nm[:8]}({st}* {conf:.2f})",
            (max(4, px - int(44 * sx)), min(h - 8, py + int(34 * sy))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.32, 0.36 * sx),
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            f"{nm[:8]}({st}* {conf:.2f})",
            (max(4, px - int(44 * sx)), min(h - 8, py + int(34 * sy))),
            cv2.FONT_HERSHEY_SIMPLEX,
            max(0.32, 0.36 * sx),
            (235, 235, 160),
            1,
            cv2.LINE_AA,
        )

    return img


class FlightRecorder:
    """Non-blocking visual + event recorder for post-match automated auditing."""

    def __init__(
        self,
        base_dir=DEFAULT_RECORDER_DIR,
        enabled=True,
        keep_last_matches=20,
        jpeg_quality=78,
        max_queue=24,
    ):
        self.base_dir = base_dir
        self.enabled = bool(enabled)
        self.keep_last_matches = max(1, int(keep_last_matches))
        self.jpeg_quality = int(jpeg_quality)
        self._queue = queue.Queue(maxsize=max(4, int(max_queue)))
        self._stop_evt = threading.Event()
        self._lock = threading.Lock()
        self._match_id = None
        self._match_dir = None
        self._anom_seq = 0
        self._frames_saved = []
        self._anom_counts = {}
        self.dropped_frames = 0
        self._worker = None
        if self.enabled:
            os.makedirs(self.base_dir, exist_ok=True)
            self._worker = threading.Thread(
                target=self._run_worker, name="flight-recorder", daemon=True
            )
            self._worker.start()

    def _run_worker(self):
        while not self._stop_evt.is_set() or not self._queue.empty():
            try:
                item = self._queue.get(timeout=0.15)
            except queue.Empty:
                continue
            try:
                kind = item[0]
                if kind == "frame":
                    _, path, frame, meta = item
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    rendered = _render_overlay(frame, meta)
                    cv2.imwrite(
                        path,
                        rendered,
                        [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
                    )
                elif kind == "event":
                    _, path, record = item
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
                elif kind == "manifest":
                    _, path, data = item
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
            except Exception as e:
                logger.debug(f"[RECORDER] worker write skipped: {e}")
            finally:
                self._queue.task_done()

    def _enqueue(self, item):
        if not self.enabled:
            return False
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            self.dropped_frames += 1
            return False

    def _prune_old_matches(self):
        if not self.enabled or not os.path.isdir(self.base_dir):
            return
        dirs = []
        for entry in os.listdir(self.base_dir):
            full = os.path.join(self.base_dir, entry)
            if os.path.isdir(full):
                try:
                    mtime = os.path.getmtime(full)
                except OSError:
                    mtime = 0.0
                dirs.append((mtime, full))
        dirs.sort(key=lambda x: x[0], reverse=True)
        for _, old_dir in dirs[self.keep_last_matches :]:
            try:
                shutil.rmtree(old_dir, ignore_errors=True)
            except Exception:
                pass

    def start_match(self, match_id, modifier=None):
        """Open a fresh match folder and enforce disk retention."""
        if not self.enabled or not match_id:
            return None
        match_dir = os.path.join(self.base_dir, _sanitize_token(match_id))
        os.makedirs(match_dir, exist_ok=True)
        with self._lock:
            self._match_id = str(match_id)
            self._match_dir = match_dir
            self._anom_seq = 0
            self._frames_saved = []
            self._anom_counts = {}
        self._prune_old_matches()
        self.record_event(
            match_id,
            1,
            "match_start",
            {"modifier": modifier, "ts": time.strftime("%Y-%m-%d %H:%M:%S")},
        )
        return match_dir

    def _ensure_match(self, state):
        mid = getattr(state, "match_id", None) if state is not None else None
        if not mid:
            mid = self._match_id or f"match_{int(time.time())}"
        if self._match_id != str(mid) or not self._match_dir:
            self.start_match(mid, modifier=getattr(state, "modifier", None))
        return self._match_id, self._match_dir

    @staticmethod
    def _extract_meta(screen, state, tag, reader=None, extra=None):
        board_map = {}
        copies = {}
        rnd = 0
        hp = None
        if state is not None:
            rnd = int(getattr(state, "round_num", 0))
            hp = getattr(state, "current_hp", None)
            copies = dict(getattr(state, "copies", {}) or {})
            for pos, nm in (getattr(state, "board_map", {}) or {}).items():
                if isinstance(pos, tuple) and len(pos) == 2:
                    board_map[f"{pos[0]},{pos[1]}"] = nm
                else:
                    board_map[str(pos)] = nm
        extra = dict(extra or {})
        elx = extra.get("elixir")
        board_count = extra.get("board_count")
        bench_count = extra.get("bench_count")
        onnx_board = extra.get("onnx_board")
        onnx_bench = extra.get("onnx_bench")

        if isinstance(screen, np.ndarray) and reader is not None:
            if board_count is None and hasattr(reader, "board_units"):
                try:
                    board_count = len(reader.board_units(screen))
                except Exception:
                    pass
            if bench_count is None and hasattr(reader, "occupied_bench_slots"):
                try:
                    bench_count = len(reader.occupied_bench_slots(screen))
                except Exception:
                    pass
            if onnx_board is None and onnx_bench is None:
                perc = getattr(reader, "perception", None)
                if perc is not None and getattr(perc, "enabled", False):
                    try:
                        p_out = perc.perceive_own(screen, reader) or {}
                        onnx_board = [
                            {
                                "name": u.name,
                                "star": int(u.star),
                                "conf": round(float(u.confidence), 3),
                                "row": u.row,
                                "col": u.col,
                                "source": getattr(u, "source", "crop"),
                            }
                            for u in p_out.get("board", ())
                        ]
                        onnx_bench = [
                            {
                                "name": u.name,
                                "star": int(u.star),
                                "conf": round(float(u.confidence), 3),
                                "slot_idx": u.slot_idx,
                                "source": getattr(u, "source", "crop"),
                            }
                            for u in p_out.get("bench", ())
                        ]
                    except Exception:
                        pass

        return {
            "round": rnd,
            "tag": tag,
            "hp": hp,
            "elixir": elx,
            "board_count": board_count,
            "bench_count": bench_count,
            "board_map": board_map,
            "copies": copies,
            "onnx_board": onnx_board or [],
            "onnx_bench": onnx_bench or [],
            "note": extra.get("note", ""),
        }

    def record_round_snapshot(self, screen, state, tag="end", reader=None, extra=None):
        """Save an annotated keyframe `R{n}_{tag}.jpg` asynchronously."""
        if not self.enabled or not isinstance(screen, np.ndarray):
            return None
        mid, mdir = self._ensure_match(state)
        rnd = int(getattr(state, "round_num", 0)) if state is not None else 0
        fname = f"R{rnd}_{_sanitize_token(tag)}.jpg"
        fpath = os.path.join(mdir, fname)
        meta = self._extract_meta(screen, state, tag, reader=reader, extra=extra)
        if not self._enqueue(("frame", fpath, screen.copy(), meta)):
            return None
        with self._lock:
            self._frames_saved.append({"round": rnd, "tag": tag, "path": os.path.abspath(fpath)})
        self.record_event(
            mid,
            rnd,
            "snapshot",
            {
                "tag": tag,
                "path": os.path.abspath(fpath),
                "elixir": meta["elixir"],
                "board_count": meta["board_count"],
                "bench_count": meta["bench_count"],
                "board_map": meta["board_map"],
                "copies": meta["copies"],
                "onnx_board": meta["onnx_board"],
                "onnx_bench": meta["onnx_bench"],
                "note": meta["note"],
            },
        )
        return os.path.abspath(fpath)

    def record_anomaly_frame(self, screen, state, code, detail="", reader=None, extra=None):
        """Save an annotated anomaly frame `R{n}_anom_{idx}_{code}.jpg` and log event."""
        if not self.enabled:
            return None
        mid, mdir = self._ensure_match(state)
        rnd = int(getattr(state, "round_num", 0)) if state is not None else 0
        with self._lock:
            self._anom_seq += 1
            seq = self._anom_seq
            self._anom_counts[code] = self._anom_counts.get(code, 0) + 1
        fpath = None
        if isinstance(screen, np.ndarray):
            fname = f"R{rnd}_anom_{seq:02d}_{_sanitize_token(code)}.jpg"
            fpath = os.path.abspath(os.path.join(mdir, fname))
            ex = dict(extra or {})
            ex.setdefault("note", f"{code}: {detail}")
            meta = self._extract_meta(screen, state, code, reader=reader, extra=ex)
            if self._enqueue(("frame", fpath, screen.copy(), meta)):
                with self._lock:
                    self._frames_saved.append({"round": rnd, "tag": code, "path": fpath})
            else:
                fpath = None
        payload = {"code": code, "detail": str(detail), "path": fpath}
        if extra:
            for k, v in extra.items():
                if k not in payload and isinstance(v, (int, float, str, bool, list, dict, type(None))):
                    payload[k] = v
        self.record_event(mid, rnd, "anomaly", payload)
        return fpath

    def record_battle_start_enemy(self, state, enemy_units, extra=None):
        """Log enemy half-board units observed at `battle_start` for Field bank extraction."""
        if not self.enabled or not enemy_units:
            return
        mid, _ = self._ensure_match(state)
        rnd = int(getattr(state, "round_num", 0)) if state is not None else 0
        serialized = [
            u.to_dict() if hasattr(u, "to_dict") else dict(u)
            for u in enemy_units
        ]
        payload = {"enemy_units": serialized, "count": len(serialized)}
        if extra:
            payload.update(extra)
        self.record_event(mid, rnd, "battle_start_enemy", payload)

    def record_event(self, match_id, round_num, kind, payload=None):
        """Append a structured JSONL event for `match_id` without blocking."""
        if not self.enabled:
            return
        with self._lock:
            mdir = self._match_dir
            if not mdir or (match_id and str(match_id) != self._match_id):
                mid_tok = _sanitize_token(match_id or self._match_id or "unknown")
                mdir = os.path.join(self.base_dir, mid_tok)
        rec = {
            "ts": round(time.time(), 3),
            "match_id": str(match_id or self._match_id or ""),
            "round": int(round_num or 0),
            "kind": str(kind),
            "payload": payload or {},
        }
        self._enqueue(("event", os.path.join(mdir, "events.jsonl"), rec))

    def finish_match(self, state=None, summary_line="", extra=None):
        """Write `manifest.json` for the finished match and flush pending frames."""
        if not self.enabled:
            return None
        with self._lock:
            mid = self._match_id
            mdir = self._match_dir
            frames = list(self._frames_saved)
            anoms = dict(self._anom_counts)
        if not mdir:
            return None
        manifest = {
            "match_id": mid,
            "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "final_place": getattr(state, "final_place", None) if state is not None else None,
            "modifier": getattr(state, "modifier", None) if state is not None else None,
            "round_end": getattr(state, "round_num", None) if state is not None else None,
            "hp_end": getattr(state, "current_hp", None) if state is not None else None,
            "summary": summary_line,
            "anomaly_counts": anoms,
            "frames": frames,
            "dropped_frames": self.dropped_frames,
        }
        if extra:
            manifest.update(extra)
        mpath = os.path.abspath(os.path.join(mdir, "manifest.json"))
        self._enqueue(("manifest", mpath, manifest))
        return mpath

    def flush(self, timeout=3.0):
        """Wait until all queued writes complete (bounded by `timeout` seconds)."""
        if not self.enabled:
            return
        deadline = time.time() + max(0.1, float(timeout))
        while not self._queue.empty() and time.time() < deadline:
            time.sleep(0.02)
        if self._queue.empty():
            try:
                self._queue.join()
            except Exception:
                pass

    def close(self):
        """Flush pending writes and stop the background thread."""
        if not self.enabled:
            return
        self.flush(timeout=2.5)
        self._stop_evt.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=1.5)
