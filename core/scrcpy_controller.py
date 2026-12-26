"""
Low-latency headless `scrcpy` H.264 stream + persistent input shell transport.

Replaces blocking `adb exec-out screencap | gzip -1` (~250-400 ms per frame)
with a live in-memory H.264 stream decoded via PyAV (`< 5 ms` frame reads) and
a persistent `adb shell` input pipe (eliminates ~150 ms Windows `adb.exe`
process-spawn overhead on every tap/swipe).

Automatically falls back to `ADBController` whenever `scrcpy-server` or `av`
is unavailable or the stream disconnects, so existing setups never break.
"""

import atexit
import glob
import logging
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import threading
import time

import cv2

from core.adb_controller import ADBController

logger = logging.getLogger(__name__)

REMOTE_SERVER_PATH = "/data/local/tmp/scrcpy-server.jar"

# scrcpy v2+/v5 binary control protocol constants (`ControlMessageReader.java`)
SC_CONTROL_MSG_TYPE_INJECT_TOUCH_EVENT = 2
AMOTION_EVENT_ACTION_DOWN = 0
AMOTION_EVENT_ACTION_UP = 1
AMOTION_EVENT_ACTION_MOVE = 2
POINTER_ID_GENERIC_FINGER = -2  # 0xFFFFFFFFFFFFFFFE (touch finger, no mouse cursor)


def encode_touch_event(
    action: int,
    x: int,
    y: int,
    width: int,
    height: int,
    pointer_id: int = POINTER_ID_GENERIC_FINGER,
    pressure: float = 1.0,
    action_button: int = 0,
    buttons: int = 0,
) -> bytes:
    """Serialize a 32-byte big-endian scrcpy `INJECT_TOUCH_EVENT` packet."""
    w = max(1, int(width))
    h = max(1, int(height))
    cx = max(0, min(w - 1, int(round(x))))
    cy = max(0, min(h - 1, int(round(y))))
    p_u16 = max(0, min(0xFFFF, int(round(float(pressure) * 0xFFFF))))
    return struct.pack(
        ">BBqiiHHHII",
        SC_CONTROL_MSG_TYPE_INJECT_TOUCH_EVENT,
        int(action) & 0xFF,
        int(pointer_id),
        cx,
        cy,
        w & 0xFFFF,
        h & 0xFFFF,
        p_u16,
        int(action_button) & 0xFFFFFFFF,
        int(buttons) & 0xFFFFFFFF,
    )


def _interpolate_drag_points(x1, y1, x2, y2, steps):
    """Smoothstep-eased intermediate `(x, y)` coordinates for fluid touch drags."""
    n = max(2, int(steps))
    pts = []
    for i in range(1, n + 1):
        t = i / float(n)
        # Smoothstep easing: gentle lift-off & precise landing on target hex
        eased = t * t * (3.0 - 2.0 * t)
        px = x1 + (x2 - x1) * eased
        py = y1 + (y2 - y1) * eased
        pts.append((px, py))
    return pts


def find_scrcpy_server():
    """Locate `(server_path, version_str)` for the installed `scrcpy` binary, or `(None, None)`."""
    candidates = []
    env_srv = os.environ.get("SCRCPY_SERVER_PATH", "").strip()
    if env_srv and os.path.isfile(env_srv):
        candidates.append(env_srv)

    which_exe = shutil.which("scrcpy")
    if which_exe:
        near = os.path.join(os.path.dirname(os.path.realpath(which_exe)), "scrcpy-server")
        if os.path.isfile(near):
            candidates.append(near)

    local_app = os.environ.get("LOCALAPPDATA", "")
    if local_app:
        pattern = os.path.join(
            local_app,
            "Microsoft",
            "WinGet",
            "Packages",
            "Genymobile.scrcpy*",
            "*",
            "scrcpy-server",
        )
        candidates.extend(sorted(glob.glob(pattern), reverse=True))

    for srv in candidates:
        version = _detect_scrcpy_version(srv)
        if version:
            return srv, version
    return None, None


def _detect_scrcpy_version(server_path):
    """Infer exact `scrcpy` version (`X.Y.Z`) matching `server_path`."""
    folder = os.path.dirname(server_path)
    exe = os.path.join(folder, "scrcpy.exe" if os.name == "nt" else "scrcpy")
    if os.path.isfile(exe):
        try:
            res = subprocess.run(
                [exe, "--version"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=5,
            )
            m = re.search(r"scrcpy\s+(\d+\.\d+(?:\.\d+)?)", res.stdout + res.stderr)
            if m:
                return m.group(1)
        except Exception:
            pass
    m = re.search(r"v(\d+\.\d+(?:\.\d+)?)", folder)
    return m.group(1) if m else None


class ScrcpyController(ADBController):
    """Drop-in low-latency upgrade to `ADBController` using headless `scrcpy-server`."""

    def __init__(
        self,
        adb_path,
        serial=None,
        max_fps=30,
        bit_rate=12_000_000,
        local_port=None,
        start_stream=True,
        persistent_shell=True,
        enable_control=True,
    ):
        super().__init__(adb_path, serial=serial)
        self.max_fps = int(max_fps)
        self.bit_rate = int(bit_rate)
        self.local_port = local_port or random.randint(27200, 27900)
        self._scid = f"{random.randint(1, 0x7FFFFFFF):08x}"
        self._server_proc = None
        self._sock = None
        self._ctrl_sock = None
        self._ctrl_lock = threading.Lock()
        self._ctrl_drain_thread = None
        self._control_requested = bool(enable_control)
        self._control_alive = False
        self._stream_size = (900, 1600)  # updated dynamically from live H.264 frames
        self._reader_thread = None
        self._stop_event = threading.Event()
        self._cond = threading.Condition()
        self._latest_frame = None
        self._latest_ts = 0.0
        self._latest_seq = 0
        self._stream_alive = False
        self._auto_reconnect = bool(start_stream)
        self._last_reconnect_ts = 0.0
        self._reconnect_attempts = 0
        self._reconnect_cooldown_s = 15.0
        self._max_reconnect_attempts = 3
        self._target_size = None  # optional (w, h) sanity resize if stream differs
        self._rec_stop = None
        self._rec_thread = None
        self._rec_path = None

        # Persistent shell pipe fallback for fast tap/swipe if binary control is unavailable
        self._use_persistent_shell = bool(persistent_shell)
        self._shell_lock = threading.Lock()
        self._shell_proc = None

        self._closed = False
        atexit.register(self.close)

        if start_stream and self.serial:
            self.start_scrcpy()
            if self._use_persistent_shell and not self._control_alive:
                self._start_input_shell()

    @property
    def stream_active(self):
        return bool(self._stream_alive and self._latest_frame is not None)

    @property
    def control_active(self):
        return bool(self._control_alive and self._ctrl_sock is not None)

    def connect(self, force: bool = False) -> bool:
        """Reconnect ADB serial and (re)start the headless scrcpy stream."""
        if force or not self.serial:
            detected = self._detect_serial()
            if detected:
                self.serial = detected
        if not self.serial:
            return False
        if force or not self._stream_alive:
            self.start_scrcpy()
        if (
            self._use_persistent_shell
            and not self._control_alive
            and (self._shell_proc is None or self._shell_proc.poll() is not None)
        ):
            self._start_input_shell()
        return True

    def start_scrcpy(self, wait_first_frame_s=4.5) -> bool:
        """Push & launch headless `scrcpy-server`, connect video (+ binary control), wait for frame 1."""
        if not self.serial:
            return False
        try:
            import av  # noqa: F401
        except ImportError:
            logger.warning("[SCRCPY] PyAV (`av`) not installed; falling back to ADB screencap")
            return False

        srv_path, version = find_scrcpy_server()
        if not srv_path or not version:
            logger.warning("[SCRCPY] scrcpy-server binary not found; falling back to ADB screencap")
            return False

        if self._control_requested:
            if self._start_scrcpy_mode(
                srv_path, version, with_control=True, wait_first_frame_s=wait_first_frame_s
            ):
                self._reconnect_attempts = 0
                return True
            logger.warning(
                "[SCRCPY] binary control startup failed; retrying video-only + persistent shell"
            )
        ok = self._start_scrcpy_mode(
            srv_path, version, with_control=False, wait_first_frame_s=wait_first_frame_s
        )
        if ok:
            self._reconnect_attempts = 0
        return ok

    def _maybe_reconnect_scrcpy(self):
        """Rate-limited auto-reconnect when the H.264 stream drops mid-match."""
        if (
            not self._auto_reconnect
            or self._closed
            or not self.serial
            or self._stream_alive
            or self._reconnect_attempts >= self._max_reconnect_attempts
        ):
            return False
        now = time.monotonic()
        if (now - self._last_reconnect_ts) < self._reconnect_cooldown_s:
            return False
        self._last_reconnect_ts = now
        self._reconnect_attempts += 1
        logger.warning(
            f"[SCRCPY] H.264 stream dropped; attempting auto-reconnect "
            f"({self._reconnect_attempts}/{self._max_reconnect_attempts})"
        )
        return self.start_scrcpy(wait_first_frame_s=3.0)

    def _start_scrcpy_mode(self, srv_path, version, with_control=True, wait_first_frame_s=4.5) -> bool:
        self.stop_scrcpy()
        self._stop_event.clear()
        self._scid = f"{random.randint(1, 0x7FFFFFFF):08x}"

        try:
            push = subprocess.run(
                self._adb_cmd("push", srv_path, REMOTE_SERVER_PATH),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=15,
            )
            if push.returncode != 0:
                logger.warning(f"[SCRCPY] adb push failed: {push.stderr.strip()}")
                return False

            # Android 14+ enforces read-only DEX/JAR for app_process (DCL security);
            # without chmod 0444, ART immediately aborts the server process!
            subprocess.run(
                self._adb_cmd("shell", "chmod", "0444", REMOTE_SERVER_PATH),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )

            fwd = subprocess.run(
                self._adb_cmd(
                    "forward",
                    f"tcp:{self.local_port}",
                    f"localabstract:scrcpy_{self._scid}",
                ),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
            )
            if fwd.returncode != 0:
                logger.warning(f"[SCRCPY] adb forward failed: {fwd.stderr.strip()}")
                return False

            major = int(str(version).split(".", 1)[0]) if str(version)[0].isdigit() else 5
            stream_meta_opt = "send_stream_meta=false" if major >= 4 else "send_codec_meta=false"
            if with_control:
                mode_args = [
                    "control=true",
                    "send_device_meta=false",
                    "send_frame_meta=false",
                    stream_meta_opt,
                    "send_dummy_byte=true",
                ]
            else:
                mode_args = [
                    "control=false",
                    "raw_stream=true",
                ]

            server_cmd = self._adb_cmd(
                "shell",
                f"CLASSPATH={REMOTE_SERVER_PATH}",
                "app_process",
                "/",
                "com.genymobile.scrcpy.Server",
                version,
                f"scid={self._scid}",
                "log_level=error",
                "tunnel_forward=true",
                "audio=false",
                *mode_args,
                "video_codec=h264",
                f"max_fps={self.max_fps}",
                f"video_bit_rate={self.bit_rate}",
            )
            self._server_proc = subprocess.Popen(
                server_cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )

            # 1. Connect video socket and read dummy byte proving server accepted
            sock = None
            deadline = time.monotonic() + 3.5
            while time.monotonic() < deadline:
                if self._server_proc.poll() is not None:
                    err = (self._server_proc.stderr.read() or b"").decode(errors="replace").strip()
                    logger.warning(f"[SCRCPY] server exited early: {err}")
                    self.stop_scrcpy()
                    return False
                try:
                    s = socket.create_connection(("127.0.0.1", self.local_port), timeout=1.0)
                    s.settimeout(1.0)
                    # scrcpy tunnel_forward sends 1 dummy byte as soon as server accepts
                    first = s.recv(1)
                    if first:
                        sock = s
                        break
                    s.close()
                except OSError:
                    time.sleep(0.08)

            if sock is None:
                logger.warning("[SCRCPY] timed out waiting for H.264 socket")
                self.stop_scrcpy()
                return False

            # 2. If binary control enabled, open second socket immediately (order: video -> control)
            ctrl_sock = None
            if with_control:
                try:
                    cs = socket.create_connection(("127.0.0.1", self.local_port), timeout=2.0)
                    cs.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    cs.settimeout(1.0)
                    ctrl_sock = cs
                except OSError as e:
                    logger.warning(f"[SCRCPY] control socket connect failed: {e}")
                    sock.close()
                    self.stop_scrcpy()
                    return False

            self._sock = sock
            with self._ctrl_lock:
                self._ctrl_sock = ctrl_sock
                self._control_alive = ctrl_sock is not None
            self._stream_alive = True
            self._reader_thread = threading.Thread(
                target=self._decode_loop, args=(sock,), name="scrcpy-h264-reader", daemon=True
            )
            self._reader_thread.start()

            if self._control_alive:
                self._ctrl_drain_thread = threading.Thread(
                    target=self._ctrl_drain_loop,
                    args=(ctrl_sock,),
                    name="scrcpy-ctrl-drain",
                    daemon=True,
                )
                self._ctrl_drain_thread.start()

            with self._cond:
                got_frame = self._cond.wait_for(
                    lambda: self._latest_frame is not None or not self._stream_alive,
                    timeout=wait_first_frame_s,
                )
            if not got_frame or self._latest_frame is None:
                logger.warning("[SCRCPY] no initial H.264 frame received; falling back")
                self.stop_scrcpy()
                return False

            fh, fw = self._latest_frame.shape[:2]
            self._stream_size = (int(fw), int(fh))
            ctrl_lbl = "binary-control" if self._control_alive else "shell-input"
            logger.info(
                f"[SCRCPY] live H.264 stream active ({fw}x{fh} @ {self.max_fps}fps, "
                f"v{version}, {ctrl_lbl}, port={self.local_port})"
            )
            return True
        except Exception as e:
            logger.warning(f"[SCRCPY] startup error ({e}); falling back")
            self.stop_scrcpy()
            return False

    def _ctrl_drain_loop(self, cs=None):
        """Drain device->client control messages (e.g. clipboard) so socket never stalls."""
        if cs is None:
            cs = self._ctrl_sock
        try:
            while not self._stop_event.is_set() and cs is not None and self._control_alive:
                try:
                    data = cs.recv(4096)
                except socket.timeout:
                    continue
                if not data:
                    break
        except Exception:
            pass
        finally:
            with self._ctrl_lock:
                if self._ctrl_sock is cs:
                    self._control_alive = False

    def _decode_loop(self, sock=None):
        """Continuously parse raw Annex-B H.264 from TCP socket into BGR numpy frames."""
        import av

        codec = av.CodecContext.create("h264", "r")
        codec.thread_type = "AUTO"
        if sock is None:
            sock = self._sock
        try:
            while not self._stop_event.is_set() and sock is not None:
                try:
                    chunk = sock.recv(65536)
                except socket.timeout:
                    if self._server_proc is not None and self._server_proc.poll() is not None:
                        break
                    continue
                if not chunk:
                    break
                for packet in codec.parse(chunk):
                    try:
                        frames = codec.decode(packet)
                    except av.AVError:
                        continue
                    for frame in frames:
                        bgr = frame.to_ndarray(format="bgr24")
                        now = time.monotonic()
                        fh, fw = bgr.shape[:2]
                        with self._cond:
                            if self._sock is not sock:
                                break
                            self._latest_frame = bgr
                            self._latest_ts = now
                            self._latest_seq += 1
                            self._stream_size = (int(fw), int(fh))
                            self._cond.notify_all()
        except Exception as e:
            if not self._stop_event.is_set():
                logger.debug(f"[SCRCPY] decode loop ended: {e}")
        finally:
            with self._cond:
                if self._sock is sock:
                    self._stream_alive = False
                self._cond.notify_all()

    @staticmethod
    def _close_proc_quietly(proc, timeout_s=1.5):
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
        try:
            proc.terminate()
            proc.wait(timeout=timeout_s)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def start_recording(self, out_path, fps=4.0, size=(450, 800)):
        """Record the live scrcpy stream to an MP4 file on a low-overhead daemon thread."""
        self.stop_recording()
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        stop_evt = threading.Event()
        self._rec_stop = stop_evt
        self._rec_path = out_path
        interval = 1.0 / max(1.0, float(fps))
        target_w, target_h = int(size[0]), int(size[1])

        def _rec_loop():
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_path, fourcc, float(fps), (target_w, target_h))
            if not writer.isOpened():
                logger.warning(f"[REC] failed to open VideoWriter at {out_path}")
                return
            logger.info(f"[REC] recording live screen to {out_path} ({target_w}x{target_h} @ {fps:.0f}fps)")
            frames_written = 0
            try:
                while not stop_evt.is_set():
                    t0 = time.monotonic()
                    with self._cond:
                        frame = self._latest_frame
                    if frame is not None and frame.size > 0:
                        small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
                        writer.write(small)
                        frames_written += 1
                    dt = time.monotonic() - t0
                    if dt < interval:
                        stop_evt.wait(interval - dt)
            finally:
                writer.release()
                logger.info(f"[REC] saved {frames_written} frames to {out_path}")

        th = threading.Thread(target=_rec_loop, name="scrcpy-video-rec", daemon=True)
        self._rec_thread = th
        th.start()
        return out_path

    def stop_recording(self):
        """Stop active MP4 screen recording cleanly and finalize the file."""
        if self._rec_stop is not None:
            self._rec_stop.set()
        if self._rec_thread is not None and self._rec_thread.is_alive():
            self._rec_thread.join(timeout=3.0)
        self._rec_stop = None
        self._rec_thread = None

    def stop_scrcpy(self):
        """Shut down H.264 stream, control socket, server process, and port forward."""
        self.stop_recording()
        self._stop_event.set()
        with self._cond:
            self._stream_alive = False
            sock = self._sock
            self._sock = None
        with self._ctrl_lock:
            self._control_alive = False
            ctrl_sock = self._ctrl_sock
            self._ctrl_sock = None
        if ctrl_sock is not None:
            try:
                ctrl_sock.close()
            except Exception:
                pass
        if sock is not None:
            try:
                sock.close()
            except Exception:
                pass
        if self._server_proc is not None:
            self._close_proc_quietly(self._server_proc, timeout_s=2.0)
            self._server_proc = None
        cur_th = threading.current_thread()
        for th in (self._reader_thread, self._ctrl_drain_thread):
            if th is not None and th.is_alive() and th is not cur_th:
                th.join(timeout=1.5)
        self._reader_thread = None
        self._ctrl_drain_thread = None
        if self.serial:
            try:
                subprocess.run(
                    self._adb_cmd("forward", "--remove", f"tcp:{self.local_port}"),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=5,
                )
            except Exception:
                pass
        with self._cond:
            self._latest_frame = None
            self._latest_ts = 0.0
            self._cond.notify_all()

    # --- Persistent ADB shell for low-latency input commands ---

    def _start_input_shell(self):
        with self._shell_lock:
            self._close_input_shell_locked()
            try:
                self._shell_proc = subprocess.Popen(
                    self._adb_cmd("shell"),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    bufsize=0,
                )
            except Exception as e:
                logger.debug(f"[SCRCPY] persistent shell failed: {e}")
                self._shell_proc = None

    def _close_input_shell_locked(self):
        if self._shell_proc is not None:
            self._close_proc_quietly(self._shell_proc, timeout_s=1.5)
            self._shell_proc = None

    def _run_shell_fast(self, cmd_str, timeout_s=4.0) -> bool:
        """Execute a single Android shell command over the persistent pipe."""
        if not self._use_persistent_shell:
            return False
        marker = f"__AGY_{random.randint(100000, 999999)}__"
        with self._shell_lock:
            if self._shell_proc is None or self._shell_proc.poll() is not None:
                self._close_input_shell_locked()
                try:
                    self._shell_proc = subprocess.Popen(
                        self._adb_cmd("shell"),
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.DEVNULL,
                        bufsize=0,
                    )
                except Exception:
                    self._shell_proc = None
                    return False
            proc = self._shell_proc
            timed_out = threading.Event()

            def _on_timeout(p=proc):
                timed_out.set()
                try:
                    p.terminate()
                except Exception:
                    pass

            timer = threading.Timer(max(0.5, float(timeout_s)), _on_timeout)
            timer.daemon = True
            timer.start()
            try:
                payload = f"{cmd_str}; echo {marker}\n".encode("utf-8")
                proc.stdin.write(payload)
                proc.stdin.flush()
                deadline = time.monotonic() + timeout_s
                m_bytes = marker.encode("utf-8")
                while not timed_out.is_set() and time.monotonic() < deadline:
                    line = proc.stdout.readline()
                    if not line:
                        self._close_input_shell_locked()
                        return False
                    if m_bytes in line:
                        return True
                self._close_input_shell_locked()
                return False
            except Exception:
                self._close_input_shell_locked()
                return False
            finally:
                timer.cancel()

    # --- Binary scrcpy control socket injection (< 5 ms latency) ---

    def _send_touch_packet(self, action, x, y, pressure=1.0) -> bool:
        """Send one 32-byte `INJECT_TOUCH_EVENT` packet over the binary control socket.

        Caller holds `self._ctrl_lock`.
        """
        cs = self._ctrl_sock
        if not self._control_alive or cs is None:
            return False
        w, h = self._stream_size
        pkt = encode_touch_event(action, x, y, w, h, pressure=pressure)
        try:
            cs.sendall(pkt)
            return True
        except OSError as e:
            logger.warning(f"[SCRCPY] binary control send failed ({e}); falling back to shell")
            self._control_alive = False
            try:
                cs.close()
            except Exception:
                pass
            if self._ctrl_sock is cs:
                self._ctrl_sock = None
            return False

    def _ctrl_tap(self, x, y, hold_s=0.032) -> bool:
        """Inject a crisp touch DOWN -> UP tap over binary control socket."""
        if not self.control_active:
            return False
        with self._ctrl_lock:
            if not self._send_touch_packet(AMOTION_EVENT_ACTION_DOWN, x, y, pressure=1.0):
                return False
            if hold_s > 0:
                time.sleep(hold_s)
            return self._send_touch_packet(AMOTION_EVENT_ACTION_UP, x, y, pressure=0.0)

    def _ctrl_swipe(
        self,
        x1,
        y1,
        x2,
        y2,
        duration_ms=220,
        hold_start_s=0.070,
        hold_end_s=0.065,
    ) -> bool:
        """Inject a smooth multi-point drag (grab pause -> 60Hz smoothstep -> settle -> release)."""
        if not self.control_active:
            return False
        dur_s = max(0.06, float(duration_ms) / 1000.0)
        steps = max(8, min(40, int(round(dur_s * 60.0))))
        step_dt = dur_s / float(steps)
        pts = _interpolate_drag_points(x1, y1, x2, y2, steps)
        with self._ctrl_lock:
            if not self._send_touch_packet(AMOTION_EVENT_ACTION_DOWN, x1, y1, pressure=1.0):
                return False
            if hold_start_s > 0:
                time.sleep(hold_start_s)
            t_start = time.monotonic()
            for i, (px, py) in enumerate(pts, 1):
                if not self._send_touch_packet(AMOTION_EVENT_ACTION_MOVE, px, py, pressure=1.0):
                    return False
                target_t = t_start + i * step_dt
                rem = target_t - time.monotonic()
                if rem > 0:
                    time.sleep(rem)
            if hold_end_s > 0:
                time.sleep(hold_end_s)
            return self._send_touch_packet(AMOTION_EVENT_ACTION_UP, x2, y2, pressure=0.0)

    # --- TransportBackend + ADBController overrides ---

    def screenshot(self, fresh_after_ts=None, max_wait_s=0.12):
        """Return latest BGR frame from live H.264 stream (< 5ms) or fall back to ADB."""
        if not self._stream_alive:
            self._maybe_reconnect_scrcpy()
        if self._stream_alive:
            with self._cond:
                if fresh_after_ts is not None and self._latest_ts < fresh_after_ts and self._stream_alive:
                    self._cond.wait_for(
                        lambda: self._latest_ts >= fresh_after_ts or not self._stream_alive,
                        timeout=max(0.01, float(max_wait_s)),
                    )
                frame = self._latest_frame if self._stream_alive else None
            if frame is not None:
                return frame.copy()
        return super().screenshot()

    def tap(self, x, y):
        if self._ctrl_tap(x, y):
            return
        if self._run_shell_fast(f"input tap {int(x)} {int(y)}"):
            return
        super().tap(x, y)

    def tap_many(self, points, delay_s=0.04):
        if not points:
            return
        if len(points) == 1:
            self.tap(*points[0])
            return
        remaining = list(points)
        if self.control_active:
            all_ok = True
            for idx, (x, y) in enumerate(points):
                if not self._ctrl_tap(x, y, hold_s=0.024):
                    all_ok = False
                    remaining = list(points[idx:])
                    break
                if delay_s > 0 and idx + 1 < len(points):
                    time.sleep(delay_s)
            if all_ok:
                return
        if len(remaining) == 1:
            if self._run_shell_fast(f"input tap {int(remaining[0][0])} {int(remaining[0][1])}"):
                return
            super().tap(*remaining[0])
            return
        cmds = [f"input tap {int(x)} {int(y)}" for x, y in remaining]
        sep = f" && sleep {delay_s:.2f} && " if delay_s > 0 else " && "
        if self._run_shell_fast(sep.join(cmds)):
            return
        super().tap_many(remaining, delay_s=delay_s)

    def swipe(self, x1, y1, x2, y2, duration_ms=220, profile=None):
        if profile == "fast_sell":
            if self._ctrl_swipe(
                x1,
                y1,
                x2,
                y2,
                duration_ms=min(int(duration_ms), 210),
                hold_start_s=0.035,
                hold_end_s=0.025,
            ):
                return
        elif self._ctrl_swipe(x1, y1, x2, y2, duration_ms=duration_ms):
            return
        cmd = f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(duration_ms)}"
        if self._run_shell_fast(cmd, timeout_s=max(4.0, duration_ms / 1000.0 + 2.5)):
            return
        super().swipe(x1, y1, x2, y2, duration_ms=duration_ms)

    def tap_and_screenshot(self, x, y, wait_s=0.14):
        if self.stream_active:
            self.tap(x, y)
            t_after = time.monotonic()
            if wait_s > 0:
                time.sleep(wait_s)
            return self.screenshot(fresh_after_ts=t_after, max_wait_s=0.10)
        return super().tap_and_screenshot(x, y, wait_s=wait_s)

    def swipe_and_screenshot(self, x1, y1, x2, y2, duration_ms=180, wait_s=0.12):
        if self.stream_active:
            self.swipe(x1, y1, x2, y2, duration_ms=duration_ms)
            t_after = time.monotonic()
            if wait_s > 0:
                time.sleep(wait_s)
            return self.screenshot(fresh_after_ts=t_after, max_wait_s=0.12)
        return super().swipe_and_screenshot(
            x1, y1, x2, y2, duration_ms=duration_ms, wait_s=wait_s
        )

    def wait_until(
        self,
        predicate,
        timeout_s=0.65,
        poll_s=0.04,
        min_wait_s=0.0,
        after_ts=None,
        fallback_sleep_s=None,
        max_adb_polls=2,
    ):
        """Event-driven wait on the live 30 FPS H.264 stream (wakes via `_cond`).

        Evaluates `predicate(frame)` whenever a new decoded frame arrives (rate-
        limited by `poll_s` so expensive SIFT predicates don't spin CPU) and
        returns immediately on the first truthy result. Falls back cleanly to
        `ADBController.wait_until` if the scrcpy stream is inactive.
        """
        if not self.stream_active:
            return super().wait_until(
                predicate,
                timeout_s=timeout_s,
                poll_s=poll_s,
                min_wait_s=min_wait_s,
                after_ts=after_ts,
                fallback_sleep_s=fallback_sleep_s,
                max_adb_polls=max_adb_polls,
            )

        t0 = after_ts if after_ts is not None else time.monotonic()
        eff_timeout = max(0.05, float(timeout_s))
        deadline = t0 + eff_timeout
        poll_interval = max(0.02, float(poll_s))

        if min_wait_s > 0:
            clamped_min = min(float(min_wait_s), eff_timeout)
            rem_min = (t0 + clamped_min) - time.monotonic()
            if rem_min > 0:
                time.sleep(rem_min)

        last_seq = -1
        last_eval_ts = 0.0
        last_frame = None
        last_res = None

        # Wait briefly for at least one frame decoded after `t0` so we never
        # evaluate a pre-action frame while the UI animation is starting.
        with self._cond:
            if self._latest_ts < t0 and self._stream_alive:
                rem = deadline - time.monotonic()
                if rem > 0:
                    self._cond.wait_for(
                        lambda: self._latest_ts >= t0 or not self._stream_alive,
                        timeout=min(rem, max(0.12, poll_interval * 2)),
                    )

        while True:
            with self._cond:
                if not self._stream_alive or self._latest_frame is None:
                    break
                cur_seq = self._latest_seq
                frame = self._latest_frame.copy() if cur_seq != last_seq else None

            now = time.monotonic()
            if frame is not None:
                last_seq = cur_seq
                last_frame = frame
                last_eval_ts = now
                last_res = predicate(frame)
                if last_res:
                    return last_frame, last_res

            rem = deadline - time.monotonic()
            if rem <= 0:
                break

            # Wait for the next H.264 frame to arrive (zero busy-wait), while
            # respecting `poll_interval` between successive predicate evaluations.
            since_eval = time.monotonic() - last_eval_ts
            if since_eval < poll_interval:
                sleep_dt = min(rem, poll_interval - since_eval)
                if sleep_dt > 0:
                    time.sleep(sleep_dt)
            rem = deadline - time.monotonic()
            if rem <= 0:
                break

            with self._cond:
                if self._latest_seq == last_seq and self._stream_alive:
                    self._cond.wait_for(
                        lambda: self._latest_seq != last_seq or not self._stream_alive,
                        timeout=min(rem, max(0.05, poll_interval)),
                    )

        # Final check if a newer frame arrived right as we exited the deadline loop
        final_frame = None
        stream_dropped = False
        with self._cond:
            if not self._stream_alive:
                stream_dropped = True
            elif self._latest_frame is not None and self._latest_seq != last_seq:
                final_frame = self._latest_frame.copy()
        if final_frame is not None:
            last_res = predicate(final_frame)
            return final_frame, last_res

        if last_frame is None or (stream_dropped and not last_res):
            last_frame = self.screenshot()
            last_res = predicate(last_frame)
        return last_frame, last_res

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        self.stop_scrcpy()
        with self._shell_lock:
            self._close_input_shell_locked()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
