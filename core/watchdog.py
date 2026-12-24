"""
Runtime watchdog for stuck loops, frozen frames, and repeated ADB errors (Lot A).

Designed to run with near-zero overhead (<0.05 ms/frame) using a strided frame
signature and `time.monotonic()` so clock adjustments cannot cause false trips.
Fully testable offline without a connected Android device.
"""

from dataclasses import dataclass, field
import hashlib
import time


def frame_signature(frame, stride=40):
    """Return a fast digest of a strided view of `frame` (None if unavailable)."""
    if frame is None:
        return None
    try:
        sample = frame[::stride, ::stride]
        if sample.size == 0:
            return None
        return hashlib.blake2b(sample.tobytes(), digest_size=8).digest()
    except Exception:
        return None


@dataclass
class WatchdogStatus:
    action: str  # "ok", "reconnect", "stop"
    reason: str = ""


@dataclass
class BotWatchdog:
    """Tracks round progress, frame freshness, and ADB error streaks."""

    stale_round_seconds: float = 180.0
    frozen_frame_limit: int = 30
    reconnect_error_streak: int = 3
    max_error_streak: int = 10
    _last_progress_ts: float = field(default_factory=time.monotonic)
    _last_sig: bytes = None
    _frozen_count: int = 0
    _error_streak: int = 0
    _last_phase: str = None
    _last_round: int = None

    def reset(self, now=None):
        """Reset all timers and counters (e.g. when a new match starts)."""
        ts = time.monotonic() if now is None else float(now)
        self._last_progress_ts = ts
        self._last_sig = None
        self._frozen_count = 0
        self._error_streak = 0
        self._last_phase = None
        self._last_round = None

    def record_error(self, reason="adb_error"):
        """Record a consecutive capture/ADB failure and recommend action."""
        self._error_streak += 1
        if self._error_streak >= self.max_error_streak:
            return WatchdogStatus("stop", f"{reason} (streak={self._error_streak})")
        if self._error_streak >= self.reconnect_error_streak:
            return WatchdogStatus("reconnect", f"{reason} (streak={self._error_streak})")
        return WatchdogStatus("ok", f"{reason} (streak={self._error_streak})")

    def record_frame(self, frame, phase=None, round_num=None, now=None):
        """Observe one captured frame and return `WatchdogStatus`."""
        ts = time.monotonic() if now is None else float(now)
        self._error_streak = 0

        if phase != self._last_phase or round_num != self._last_round:
            self._last_phase = phase
            self._last_round = round_num
            self._last_progress_ts = ts

        sig = frame_signature(frame)
        if sig is not None:
            if sig == self._last_sig:
                self._frozen_count += 1
            else:
                self._last_sig = sig
                self._frozen_count = 0

        if self._frozen_count >= self.frozen_frame_limit:
            repeats = self._frozen_count
            self._frozen_count = 0
            return WatchdogStatus(
                "reconnect", f"frozen_frame (repeats={repeats})"
            )

        # Only trip stale-round watchdog while actively inside a match phase
        if phase in ("deploy", "battle") and (ts - self._last_progress_ts) >= self.stale_round_seconds:
            elapsed = int(ts - self._last_progress_ts)
            return WatchdogStatus("stop", f"stale_round ({elapsed}s without transition)")

        return WatchdogStatus("ok")
