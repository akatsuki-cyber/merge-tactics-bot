"""
Async compute/action pipeline decoupling planning from input animations (Lot F).

While the Android device plays a 280-460 ms swipe/tap animation, a background
worker thread prepares the next decision so total per-action cycle latency drops
to `max(input_time, compute_time)` instead of `input_time + compute_time`.
"""

from concurrent.futures import ThreadPoolExecutor
import time


class AsyncDecisionRunner:
    """Single-worker overlapping executor for decision computation and device I/O."""

    def __init__(self):
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mt-think")
        self._pending = None
        self.last_compute_ms = 0.0

    def submit_think(self, fn, *args, **kwargs):
        """Schedule `fn(*args, **kwargs)` to run while the previous ADB action animates."""
        def _timed():
            t0 = time.perf_counter()
            res = fn(*args, **kwargs)
            self.last_compute_ms = (time.perf_counter() - t0) * 1000.0
            return res

        self._pending = self._executor.submit(_timed)
        return self._pending

    def collect_think(self, timeout=5.0):
        """Wait for and return the scheduled decision result (None if none pending)."""
        if self._pending is None:
            return None
        fut = self._pending
        self._pending = None
        return fut.result(timeout=timeout)

    def run_overlapped(self, action_fn, think_fn, timeout=5.0):
        """Run `think_fn()` in parallel with `action_fn()` and return `(action_res, think_res)`."""
        self.submit_think(think_fn)
        action_res = action_fn()
        think_res = self.collect_think(timeout=timeout)
        return action_res, think_res

    def close(self):
        self._executor.shutdown(wait=False)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
        return False
