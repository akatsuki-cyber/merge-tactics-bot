"""
Async compute/action pipeline decoupling planning from input animations (Lot F).

While the Android device plays a 280-460 ms swipe/tap animation, a background
worker thread prepares the next decision so total per-action cycle latency drops
to `max(input_time, compute_time)` instead of `input_time + compute_time`.
"""

from concurrent.futures import ThreadPoolExecutor
import threading
import time


class AsyncDecisionRunner:
    """Single-worker overlapping executor for decision computation and device I/O."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mt-think")
        self._lock = threading.Lock()
        self._pending = None
        self._closed = False
        self.last_compute_ms = 0.0

    def submit_think(self, fn, *args, **kwargs):
        """Schedule `fn(*args, **kwargs)` to run while the previous ADB action animates."""
        def _timed():
            t0 = time.perf_counter()
            res = fn(*args, **kwargs)
            self.last_compute_ms = (time.perf_counter() - t0) * 1000.0
            return res

        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncDecisionRunner is closed")
            if self._pending is not None:
                self._pending.cancel()
            fut = self._executor.submit(_timed)
            self._pending = fut
            return fut

    def collect_think(self, timeout=5.0):
        """Wait for and return the scheduled decision result (None if none pending)."""
        with self._lock:
            fut = self._pending
            self._pending = None
        if fut is None:
            return None
        return fut.result(timeout=timeout)

    def run_overlapped(self, action_fn, think_fn, timeout=5.0):
        """Run `think_fn()` in parallel with `action_fn()` and return `(action_res, think_res)`."""
        fut = self.submit_think(think_fn)
        try:
            action_res = action_fn()
        except Exception:
            with self._lock:
                if self._pending is fut:
                    self._pending = None
            fut.cancel()
            raise
        think_res = self.collect_think(timeout=timeout)
        return action_res, think_res

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            fut = self._pending
            self._pending = None
        if fut is not None:
            fut.cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False
