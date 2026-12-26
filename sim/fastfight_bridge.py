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

from sim.combat_2d import ENGINE_VERSION, simulate_combat_2d

logger = logging.getLogger(__name__)
_STALE_WARNED = False

DEFAULT_BINARY_PATHS = (
    os.path.join("sim", "bin", "fastfight.exe"),
    os.path.join("sim_fastfight", "target", "release", "fastfight.exe"),
    os.path.join("sim", "bin", "fastfight"),
    os.path.join("sim_fastfight", "target", "release", "fastfight"),
)


def _newest_rust_src_mtime(root):
    src_dir = os.path.join(root, "sim_fastfight", "src")
    if not os.path.isdir(src_dir):
        return 0.0
    newest = 0.0
    for fn in os.listdir(src_dir):
        if fn.endswith(".rs"):
            try:
                mt = os.path.getmtime(os.path.join(src_dir, fn))
                if mt > newest:
                    newest = mt
            except OSError:
                pass
    return newest


def find_fastfight_binary(explicit_path=None, allow_stale=False):
    global _STALE_WARNED
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    allow_stale = allow_stale or (os.environ.get("MT_ALLOW_STALE_FASTFIGHT", "0") == "1")
    src_mtime = 0.0 if allow_stale else _newest_rust_src_mtime(root)

    candidates = []
    if explicit_path and os.path.isfile(explicit_path):
        candidates.append(os.path.abspath(explicit_path))
    else:
        for rel in DEFAULT_BINARY_PATHS:
            cand = os.path.join(root, rel)
            if os.path.isfile(cand):
                candidates.append(cand)

    for cand in candidates:
        if src_mtime > 0.0:
            try:
                if os.path.getmtime(cand) + 1.0 < src_mtime:
                    if not _STALE_WARNED:
                        _STALE_WARNED = True
                        logger.warning(
                            "[FASTFIGHT] Ignoring stale Rust binary %s (older than sim_fastfight/src/*.rs; "
                            "rebuild with `cargo build --release` or CI build-fastfight.yml). Using Python v%d.",
                            cand,
                            ENGINE_VERSION,
                        )
                    continue
            except OSError:
                continue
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
            # Protocol version handshake: ensure binary matches Python ENGINE_VERSION
            self._proc.stdin.write('{"cmd":"version"}\n')
            self._proc.stdin.flush()
            vline = self._proc.stdout.readline()
            vdata = json.loads(vline) if vline else {}
            if not isinstance(vdata, dict) or int(vdata.get("version", 0)) != ENGINE_VERSION:
                logger.warning(
                    "[FASTFIGHT] Rust binary version mismatch (got %s, expected %d); falling back to Python",
                    vdata.get("version"),
                    ENGINE_VERSION,
                )
                self._kill_proc_locked()
                self._rust_failed = True
                return None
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
                ability_time_scale=b.get("ability_time_scale"),
                use_s12_ref_stats=b.get("use_s12_ref_stats"),
            )
            for b in battles
        ]

    def simulate_one(self, team_a, team_b, match_modifier="none", seed=42):
        return self.simulate_batch(
            [{"team_a": team_a, "team_b": team_b, "modifier": match_modifier, "seed": int(seed)}]
        )[0]

    def shop_lookahead(self, lookahead_req: dict) -> dict:
        """Run Monte-Carlo end-of-deploy shop lookahead in Rust (or 1:1 Python fallback)."""
        if self.binary_path and not self._rust_failed:
            with self._lock:
                proc = self._ensure_daemon_locked()
                if proc is not None:
                    try:
                        req = json.dumps(
                            {"cmd": "lookahead", "lookahead": lookahead_req},
                            separators=(",", ":"),
                        )
                        proc.stdin.write(req + "\n")
                        proc.stdin.flush()
                        line = proc.stdout.readline()
                        if line:
                            resp = json.loads(line)
                            if isinstance(resp, dict) and "option_values" in resp:
                                return resp
                    except Exception as e:
                        logger.warning(f"[FASTFIGHT] lookahead daemon error ({e}); falling back to Python")
                        self._kill_proc_locked()
                        self._rust_failed = True
        from core.bellman_search import simulate_shop_lookahead_py
        return simulate_shop_lookahead_py(lookahead_req)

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
