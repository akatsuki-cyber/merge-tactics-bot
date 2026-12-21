"""
Event-driven UI synchronization helpers for low-latency transports (`scrcpy`).

Under ADB `screencap`, every screenshot implicitly added ~400-800 ms of latency
so short fixed sleeps (`time.sleep(0.14..0.22)`) accidentally waited long enough
for Android UI animations (shop deduction, unit panel fade-in, sell swipe,
results highlight) to finish.

Under headless `scrcpy` (5-22 ms frames at 30 FPS), those same fixed sleeps
read stale/mid-animation frames. `wait_for_frame()` replaces blind sleeps with
a predicate evaluated reactively on incoming frames:
- Fast path: returns the exact millisecond the UI reflects the action (~120 ms).
- Safe path: waits up to `timeout_s` (e.g. 0.65 s) when Android/server lags.
- Test-friendly: mocks/FakeADB without `wait_until` evaluate once with 0 sleep.
"""

import time


def is_fast_transport(adb) -> bool:
    """True when `adb` streams live frames (e.g. active `ScrcpyController`)."""
    return bool(getattr(adb, "stream_active", False))


def wait_for_frame(
    adb,
    predicate,
    timeout_s=0.65,
    poll_s=0.04,
    min_wait_s=0.0,
    after_ts=None,
    fallback_sleep_s=None,
    max_adb_polls=2,
):
    """Wait until `predicate(screen)` returns a truthy value or `timeout_s` elapses.

    Returns `(screen, result)` where `result` is the latest predicate return value.
    """
    if adb is None:
        return None, None

    wait_fn = getattr(adb, "wait_until", None)
    if callable(wait_fn):
        return wait_fn(
            predicate,
            timeout_s=timeout_s,
            poll_s=poll_s,
            min_wait_s=min_wait_s,
            after_ts=after_ts,
            fallback_sleep_s=fallback_sleep_s,
            max_adb_polls=max_adb_polls,
        )

    # Lightweight mock / unit-test FakeADB: single immediate screenshot, zero sleeps
    screen = adb.screenshot()
    return screen, predicate(screen)
