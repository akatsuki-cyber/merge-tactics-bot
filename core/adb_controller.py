"""
ADB controller module for the Merge Tactics bot.
Handles all Android Debug Bridge interactions.
"""

import os
import subprocess
import time
import zlib
import cv2
import numpy as np
import logging

logger = logging.getLogger(__name__)

# BlueStacks exposes adb on localhost, but adb never discovers it by itself:
# without an explicit "adb connect" the device stays invisible and every
# command fails with "no devices/emulators found". These endpoints are tried
# when no device is attached. Override with ADB_ENDPOINTS="host:port,...",
# or disable the fallback entirely with ADB_AUTO_CONNECT=0.
DEFAULT_ADB_ENDPOINTS = ("127.0.0.1:5555", "127.0.0.1:5556", "127.0.0.1:5565")
AUTO_CONNECT_TIMEOUT = 5
ADB_COMMAND_TIMEOUT = 10


def _auto_connect_enabled():
    return os.environ.get("ADB_AUTO_CONNECT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _auto_connect_endpoints():
    raw = os.environ.get("ADB_ENDPOINTS", "")
    endpoints = [e.strip() for e in raw.split(",") if e.strip()]
    return endpoints or list(DEFAULT_ADB_ENDPOINTS)


class ADBController:
    def __init__(self, adb_path, serial=None):
        self.adb_path = adb_path
        # BlueStacks exposes the same instance twice (emulator-5554 + 127.0.0.1:5555),
        # so a bare "adb" call fails with "more than one device/emulator".
        self.serial = serial or os.environ.get("ADB_SERIAL") or self._detect_serial()

    def _list_devices(self):
        """Serials of the devices adb currently reports as online"""
        result = subprocess.run(
            [self.adb_path, "devices"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=15,
        )

        devices = []
        for line in result.stdout.splitlines()[1:]:
            parts = line.split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices

    def _auto_connect(self):
        """Try to attach a local emulator and return the online devices"""
        for endpoint in _auto_connect_endpoints():
            try:
                result = subprocess.run(
                    [self.adb_path, "connect", endpoint],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=AUTO_CONNECT_TIMEOUT,
                )
            except Exception as e:
                logger.debug(f"adb connect {endpoint} failed: {e}")
                continue

            output = (result.stdout + result.stderr).strip()
            last_line = output.splitlines()[-1] if output else ""
            if not last_line.startswith(("connected to", "already connected to")):
                logger.debug(f"adb connect {endpoint}: {last_line or 'no output'}")
                continue

            devices = self._list_devices()
            if endpoint in devices:
                logger.info(f"Auto-connected adb device {endpoint}")
                return devices
            logger.debug(f"adb connect {endpoint} reported success but device is not online")

        return []

    def _detect_serial(self):
        """Pick the device to control when more than one is attached"""
        try:
            devices = self._list_devices()
        except Exception as e:
            logger.warning(f"Could not list adb devices: {e}")
            devices = []

        if not devices and _auto_connect_enabled():
            logger.info("No adb device found, trying to auto-connect to a local emulator")
            try:
                devices = self._auto_connect()
            except Exception as e:
                logger.warning(f"Auto-connect failed: {e}")
                devices = []

        if not devices:
            logger.warning("No online adb device found")
            return None

        if len(devices) == 1:
            logger.info(f"Using adb device {devices[0]}")
            return devices[0]

        emulator = next((d for d in devices if d.startswith("emulator-")), devices[0])
        logger.warning(
            f"Multiple adb devices ({', '.join(devices)}), using {emulator}. "
            f"Set ADB_SERIAL to override."
        )
        return emulator

    def connect(self) -> bool:
        """Verify or re-detect the attached ADB device serial."""
        detected = self._detect_serial()
        if detected:
            self.serial = detected
            return True
        return bool(self.serial)

    def _adb_cmd(self, *args):
        """Build an adb command bound to the selected device"""
        cmd = [self.adb_path]
        if self.serial:
            cmd += ["-s", self.serial]
        return cmd + list(args)

    @staticmethod
    def _decode_raw_rgba(raw):
        """Decode raw Android `screencap` RGBA_8888 payload into a BGR numpy image."""
        if not raw or len(raw) < 16:
            return None
        w, h, fmt = np.frombuffer(raw[:12], dtype=np.uint32)
        w, h, fmt = int(w), int(h), int(fmt)
        # Pixel format 1 = RGBA_8888 (4 bytes per pixel)
        expected_pixels = w * h * 4
        if fmt != 1 or w <= 0 or h <= 0 or len(raw) < expected_pixels + 12:
            return None
        header_len = len(raw) - expected_pixels
        if header_len not in (12, 16):
            return None
        arr = np.frombuffer(raw, dtype=np.uint8, offset=header_len).reshape((h, w, 4))
        return cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)

    def _screenshot_raw_gzip(self):
        """Capture via `screencap | gzip -1` (~2.2x faster over USB 2.0 than raw RGBA)."""
        result = subprocess.run(
            self._adb_cmd("exec-out", "screencap | gzip -1"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=ADB_COMMAND_TIMEOUT,
        )
        data = result.stdout
        if not data or len(data) < 20 or data[:2] != b"\x1f\x8b":
            return None
        try:
            raw = zlib.decompress(data, 16 + zlib.MAX_WBITS)
        except zlib.error:
            return None
        return self._decode_raw_rgba(raw)

    def _screenshot_raw(self):
        """Capture a frame via raw RGBA screencap (avoids on-device PNG encoding)."""
        result = subprocess.run(
            self._adb_cmd("exec-out", "screencap"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=ADB_COMMAND_TIMEOUT,
        )
        return self._decode_raw_rgba(result.stdout)

    def _screenshot_png(self):
        """Fallback screenshot via PNG-encoded screencap."""
        result = subprocess.run(
            self._adb_cmd("exec-out", "screencap", "-p"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=ADB_COMMAND_TIMEOUT,
        )
        if not result.stdout:
            error = result.stderr.decode(errors="replace").strip() or "empty output"
            logger.error(f"Screenshot failed: {error}")
            raise RuntimeError(f"Screenshot failed: {error}")

        img = cv2.imdecode(np.frombuffer(result.stdout, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            logger.error("Screenshot failed: could not decode image")
            raise RuntimeError("Screenshot failed: could not decode image")
        return img

    def screenshot(self):
        """Take a screenshot using ADB (fast gzip-1 raw RGBA with raw/PNG fallback)."""
        try:
            img = self._screenshot_raw_gzip()
            if img is not None:
                return img
            img = self._screenshot_raw()
            if img is not None:
                return img
            return self._screenshot_png()
        except Exception as e:
            logger.error(f"Screenshot failed: {e}")
            raise

    def tap(self, x, y):
        """Perform a tap at coordinates (x, y)"""
        try:
            subprocess.run(
                self._adb_cmd("shell", "input", "tap", str(int(x)), str(int(y))),
                timeout=ADB_COMMAND_TIMEOUT,
            )
        except Exception as e:
            logger.error(f"Tap failed at ({x}, {y}): {e}")
            raise

    def tap_many(self, points, delay_s=0.08):
        """Tap several coordinates in a single ADB shell call (saves process overhead)."""
        if not points:
            return
        if len(points) == 1:
            self.tap(*points[0])
            return
        cmds = [f"input tap {int(x)} {int(y)}" for x, y in points]
        sep = f" && sleep {delay_s:.2f} && " if delay_s > 0 else " && "
        timeout_s = max(float(ADB_COMMAND_TIMEOUT), len(points) * (max(0.0, delay_s) + 0.5) + 5.0)
        try:
            subprocess.run(self._adb_cmd("shell", sep.join(cmds)), timeout=timeout_s)
        except Exception as e:
            logger.error(f"Batch tap failed for {points}: {e}")
            raise

    def swipe(self, x1, y1, x2, y2, duration_ms=220):
        """Perform a drag/swipe gesture from (x1, y1) to (x2, y2)."""
        timeout_s = max(float(ADB_COMMAND_TIMEOUT), float(duration_ms) / 1000.0 + 5.0)
        try:
            subprocess.run(
                self._adb_cmd(
                    "shell",
                    "input",
                    "swipe",
                    str(int(x1)),
                    str(int(y1)),
                    str(int(x2)),
                    str(int(y2)),
                    str(int(duration_ms)),
                ),
                timeout=timeout_s,
            )
        except Exception as e:
            logger.error(f"Swipe failed ({x1},{y1})->({x2},{y2}): {e}")
            raise

    def tap_and_screenshot(self, x, y, wait_s=0.10):
        """Tap (x, y), wait `wait_s`, and capture a gzip-1 frame in ONE ADB call.

        Saves an entire Windows adb.exe process spawn + Android shell startup
        on every shop purchase (~200-300ms faster per buy/merge!).
        """
        cmd = (
            f"input tap {int(x)} {int(y)} >/dev/null 2>&1; "
            f"sleep {max(0.02, wait_s):.2f}; "
            f"screencap | gzip -1"
        )
        try:
            result = subprocess.run(
                self._adb_cmd("exec-out", cmd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=max(float(ADB_COMMAND_TIMEOUT), float(wait_s) + 5.0),
            )
            data = result.stdout
            if data and len(data) >= 20 and data[:2] == b"\x1f\x8b":
                raw = zlib.decompress(data, 16 + zlib.MAX_WBITS)
                img = self._decode_raw_rgba(raw)
                if img is not None:
                    return img
        except Exception as e:
            logger.debug(f"tap_and_screenshot fallback: {e}")
        return self.screenshot()

    def swipe_and_screenshot(self, x1, y1, x2, y2, duration_ms=180, wait_s=0.12):
        """Swipe (x1,y1)->(x2,y2), wait `wait_s`, and capture a gzip-1 frame in ONE ADB call."""
        cmd = (
            f"input swipe {int(x1)} {int(y1)} {int(x2)} {int(y2)} {int(duration_ms)} >/dev/null 2>&1; "
            f"sleep {max(0.02, wait_s):.2f}; "
            f"screencap | gzip -1"
        )
        try:
            result = subprocess.run(
                self._adb_cmd("exec-out", cmd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=max(float(ADB_COMMAND_TIMEOUT), float(duration_ms) / 1000.0 + float(wait_s) + 5.0),
            )
            data = result.stdout
            if data and len(data) >= 20 and data[:2] == b"\x1f\x8b":
                raw = zlib.decompress(data, 16 + zlib.MAX_WBITS)
                img = self._decode_raw_rgba(raw)
                if img is not None:
                    return img
        except Exception as e:
            logger.debug(f"swipe_and_screenshot fallback: {e}")
        return self.screenshot()

    def wait_until(
        self,
        predicate,
        timeout_s=0.65,
        poll_s=0.08,
        min_wait_s=0.0,
        after_ts=None,
        fallback_sleep_s=None,
        max_adb_polls=2,
    ):
        """Poll `predicate(screen)` on ADB screenshots (bounded by `max_adb_polls`).

        Each ADB `screencap` already takes ~300-700 ms, so wait `fallback_sleep_s`
        (or `min_wait_s`) before the first capture and retry at most `max_adb_polls`
        times within `timeout_s`.
        """
        t0 = after_ts if after_ts is not None else time.monotonic()
        deadline = t0 + max(0.05, float(timeout_s))
        initial_sleep = (
            float(fallback_sleep_s)
            if fallback_sleep_s is not None
            else float(min_wait_s)
        )
        if initial_sleep > 0:
            rem = (t0 + initial_sleep) - time.monotonic()
            if rem > 0:
                time.sleep(rem)

        screen = None
        result = None
        attempts = max(1, int(max_adb_polls))
        for i in range(attempts):
            screen = self.screenshot()
            result = predicate(screen)
            if result:
                return screen, result
            if i + 1 >= attempts:
                break
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            time.sleep(min(rem, max(0.05, float(poll_s))))
        return screen, result
