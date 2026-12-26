"""
Python <-> Rust FastFight bridge (`sim/bin/fastfight.exe`) with seamless pure-Python fallback.

When the compiled Rust binary `sim/bin/fastfight.exe` is present, keeps a
persistent stdin/stdout NDJSON daemon process alive (`--daemon`) for batch
simulation at ~100-200x Python speed (~5-15 us/battle). When absent (e.g. dev
machine before CI artifact download), executes the exact same 2D Hex specification
via `sim.combat_2d.simulate_combat_2d`.
"""

import atexit
import json
import logging
import os
import subprocess
import threading

from sim.combat_2d import simulate_combat_2d

logger = logging.getLogger(__name__)

DEFAULT_BINARY_PATHS = (
    os.path.join("sim", "bin", "fastfight.exe"),
    os.path.join("sim_fastfight", "target", "release", "fastfight.exe"),
    os.path.join("sim", "bin", "fastfight"),
    os.path.join("sim_fastfight", "target", "release", "fastfight"),
)


def find_fastfight_binary(explicit_path=None):
    if explicit_path and os.path.isfile(explicit_path):
        return os.path.abspath(explicit_path)
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for rel in DEFAULT_BINARY_PATHS:
        cand = os.path.join(root, rel)
        if os.path.isfile(cand):
            return cand
    return None


class FastFightEngine:
    """Thread-safe batch interface to Rust `fastfight` with transparent Python fallback."""

    def __init__(self, binary_path=None, prefer_rust=True):
        self.binary_path = find_fastfight_binary(binary_path) if prefer_rust else None
        self._proc = None
        self._lock = threading.Lock()
        self._rust_failed = False
        if self.binary_path:
            atexit.register(self.close)

    @property
    def backend(self):
        return "rust" if (self.binary_path and not self._rust_failed) else "python"

    def _ensure_daemon_locked(self):
        if not self.binary_path or self._rust_failed:
            return None
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        try:
            self._proc = subprocess.Popen(
                [self.binary_path, "--daemon"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                bufsize=1,
            )
            return self._proc
        except Exception as e:
            logger.warning(f"[FASTFIGHT] failed to spawn Rust daemon ({e}); falling back to Python")
            self._rust_failed = True
            self._proc = None
            return None

    def simulate_batch(self, battles):
        """Simulate a list of battle dicts `[{team_a, team_b, modifier, seed}, ...]`."""
        if not battles:
            return []
        if self.binary_path and not self._rust_failed:
            with self._lock:
                proc = self._ensure_daemon_locked()
                if proc is not None:
                    try:
                        req = json.dumps({"cmd": "batch", "battles": battles}, separators=(",", ":"))
                        proc.stdin.write(req + "\n")
                        proc.stdin.flush()
                        line = proc.stdout.readline()
                        if line:
                            resp = json.loads(line)
                            if isinstance(resp, dict) and isinstance(resp.get("results"), list):
                                return resp["results"]
                    except Exception as e:
                        logger.warning(f"[FASTFIGHT] daemon error ({e}); falling back to Python")
                        self._kill_proc_locked()
                        self._rust_failed = True

        return [
            simulate_combat_2d(
                b["team_a"],
                b["team_b"],
                match_modifier=b.get("modifier", "none"),
                seed=int(b.get("seed", 42)),
            )
            for b in battles
        ]

    def simulate_one(self, team_a, team_b, match_modifier="none", seed=42):
        return self.simulate_batch(
            [{"team_a": team_a, "team_b": team_b, "modifier": match_modifier, "seed": int(seed)}]
        )[0]

    def _kill_proc_locked(self):
        if self._proc is not None:
            try:
                for stream in (self._proc.stdin, self._proc.stdout, self._proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                self._proc.terminate()
                self._proc.wait(timeout=1.5)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def close(self):
        with self._lock:
            self._kill_proc_locked()


_DEFAULT_ENGINE = None


def get_default_engine():
    global _DEFAULT_ENGINE
    if _DEFAULT_ENGINE is None:
        _DEFAULT_ENGINE = FastFightEngine()
    return _DEFAULT_ENGINE
