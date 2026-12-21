"""
Abstract Android transport interface preparing future `scrcpy` migration (Lot F).

Allows `bot.py` and offline tests to depend on a single minimal contract
(`TransportBackend`) implemented today by `ADBController` and ready for a
low-latency H.264 `ScrcpyController` backend later.
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class TransportBackend(Protocol):
    """Minimal capture + input contract for an Android game device."""

    def connect(self) -> bool:
        ...

    def screenshot(self):
        ...

    def tap(self, x: int, y: int) -> None:
        ...

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        ...


class MockTransport:
    """In-memory mock transport for deterministic offline testing."""

    def __init__(self, frames=None):
        self.frames = list(frames or ())
        self.actions = []
        self.connected = False
        self._idx = 0

    def connect(self) -> bool:
        self.connected = True
        return True

    def screenshot(self):
        if not self.frames:
            return None
        frame = self.frames[min(self._idx, len(self.frames) - 1)]
        self._idx += 1
        return frame

    def tap(self, x: int, y: int) -> None:
        self.actions.append(("tap", int(x), int(y)))

    def swipe(self, x1: int, y1: int, x2: int, y2: int, duration_ms: int = 300) -> None:
        self.actions.append(("swipe", int(x1), int(y1), int(x2), int(y2), int(duration_ms)))
