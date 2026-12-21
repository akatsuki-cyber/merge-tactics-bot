"""Unit tests for P1 binary scrcpy control injection (`INJECT_TOUCH_EVENT`) and hex(2,0) calibration."""

import socket
import struct
import threading
import time
import unittest

from config.board_layout import HEALTH_BAR_TO_BODY_DY
from core.board_state import BoardReader
from core.scrcpy_controller import (
    AMOTION_EVENT_ACTION_DOWN,
    AMOTION_EVENT_ACTION_MOVE,
    AMOTION_EVENT_ACTION_UP,
    POINTER_ID_GENERIC_FINGER,
    SC_CONTROL_MSG_TYPE_INJECT_TOUCH_EVENT,
    ScrcpyController,
    encode_touch_event,
)


def _make_loopback_pair():
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    client = socket.create_connection(("127.0.0.1", port), timeout=2.0)
    peer, _ = srv.accept()
    srv.close()
    peer.settimeout(2.0)
    return client, peer


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            break
        buf.extend(chunk)
    return bytes(buf)


class TestP1BinaryControlAndHexCalibration(unittest.TestCase):
    def test_encode_touch_event_32_byte_wire_format(self):
        pkt = encode_touch_event(
            AMOTION_EVENT_ACTION_DOWN,
            450,
            1460,
            900,
            1600,
            pressure=1.0,
        )
        self.assertEqual(len(pkt), 32)
        mtype, act, pid, x, y, w, h, press, abtn, btns = struct.unpack(">BBqiiHHHII", pkt)
        self.assertEqual(mtype, SC_CONTROL_MSG_TYPE_INJECT_TOUCH_EVENT)
        self.assertEqual(act, AMOTION_EVENT_ACTION_DOWN)
        self.assertEqual(pid, POINTER_ID_GENERIC_FINGER)
        self.assertEqual((x, y), (450, 1460))
        self.assertEqual((w, h), (900, 1600))
        self.assertEqual(press, 0xFFFF)
        self.assertEqual((abtn, btns), (0, 0))

        # Coordinates out of bounds must clamp cleanly into [0..w-1, 0..h-1]
        pkt_clamped = encode_touch_event(
            AMOTION_EVENT_ACTION_UP, -15, 2500, 900, 1600, pressure=0.0
        )
        _, act2, _, x2, y2, _, _, press2, _, _ = struct.unpack(">BBqiiHHHII", pkt_clamped)
        self.assertEqual(act2, AMOTION_EVENT_ACTION_UP)
        self.assertEqual((x2, y2), (0, 1599))
        self.assertEqual(press2, 0)

    def test_ctrl_tap_sends_down_and_up_over_loopback_socket(self):
        client, peer = _make_loopback_pair()
        ctrl = ScrcpyController("adb", serial="fake", start_stream=False, persistent_shell=False)
        ctrl._ctrl_sock = client
        ctrl._control_alive = True
        ctrl._stream_size = (900, 1600)

        try:
            t0 = time.monotonic()
            ctrl.tap(255, 1460)
            elapsed = time.monotonic() - t0
            raw = _recv_exact(peer, 64)
        finally:
            peer.close()
            ctrl.close()

        self.assertEqual(len(raw), 64)
        self.assertLess(elapsed, 0.25)
        down = struct.unpack(">BBqiiHHHII", raw[:32])
        up = struct.unpack(">BBqiiHHHII", raw[32:64])
        self.assertEqual(down[1], AMOTION_EVENT_ACTION_DOWN)
        self.assertEqual((down[3], down[4]), (255, 1460))
        self.assertEqual(down[7], 0xFFFF)
        self.assertEqual(up[1], AMOTION_EVENT_ACTION_UP)
        self.assertEqual((up[3], up[4]), (255, 1460))
        self.assertEqual(up[7], 0)

    def test_ctrl_swipe_sends_smooth_multipoint_drag_over_loopback_socket(self):
        client, peer = _make_loopback_pair()
        ctrl = ScrcpyController("adb", serial="fake", start_stream=False, persistent_shell=False)
        ctrl._ctrl_sock = client
        ctrl._control_alive = True
        ctrl._stream_size = (900, 1600)

        received = bytearray()

        def _drain():
            try:
                while True:
                    chunk = peer.recv(4096)
                    if not chunk:
                        break
                    received.extend(chunk)
            except OSError:
                pass

        th = threading.Thread(target=_drain, daemon=True)
        th.start()
        try:
            ctrl.swipe(214, 1270, 222, 1188, duration_ms=100)
            client.shutdown(socket.SHUT_WR)
            th.join(timeout=2.0)
        finally:
            peer.close()
            ctrl.close()

        self.assertEqual(len(received) % 32, 0)
        pkts = [
            struct.unpack(">BBqiiHHHII", received[i : i + 32])
            for i in range(0, len(received), 32)
        ]
        # 1 DOWN + >=8 MOVE + 1 UP
        self.assertGreaterEqual(len(pkts), 10)
        self.assertEqual(pkts[0][1], AMOTION_EVENT_ACTION_DOWN)
        self.assertEqual((pkts[0][3], pkts[0][4]), (214, 1270))
        for p in pkts[1:-1]:
            self.assertEqual(p[1], AMOTION_EVENT_ACTION_MOVE)
            self.assertEqual(p[7], 0xFFFF)
        self.assertEqual(pkts[-1][1], AMOTION_EVENT_ACTION_UP)
        self.assertEqual((pkts[-1][3], pkts[-1][4]), (222, 1188))
        self.assertEqual(pkts[-1][7], 0)

    def test_ctrl_tap_falls_back_to_shell_when_control_socket_drops(self):
        client, peer = _make_loopback_pair()
        client.close()
        peer.close()

        ctrl = ScrcpyController("adb", serial="fake", start_stream=False, persistent_shell=False)
        ctrl._ctrl_sock = client
        ctrl._control_alive = True
        shell_calls = []
        ctrl._run_shell_fast = lambda cmd, timeout_s=4.0: (shell_calls.append(cmd) or True)

        ctrl.tap(405, 1460)
        ctrl.close()

        self.assertFalse(ctrl.control_active)
        self.assertEqual(shell_calls, ["input tap 405 1460"])

    def test_health_bar_to_body_dy_maps_all_live_logged_bars_to_true_hex(self):
        # Every single live bar logged during our 5-match Redmi Pad Pro session
        # (bar_x, bar_y) with standard bar width ~60px (bx = bar_x + 30)
        live_samples = [
            ((543, 830), (0, 3)),   # frontline row 0 col 3
            ((354, 842), (0, 1)),   # frontline row 0 col 1
            ((449, 986), (2, 2)),   # mid-back row 2 col 2
            ((450, 976), (2, 2)),   # mid-back row 2 col 2
            ((209, 1050), (3, 0)),  # backline row 3 col 0 (previously mis-snapped to (2,0)!)
            ((208, 1042), (3, 0)),  # backline row 3 col 0 (previously mis-snapped to (2,0)!)
            ((208, 1052), (3, 0)),  # backline row 3 col 0 (previously mis-snapped to (2,0)!)
            ((498, 1040), (3, 3)),  # backline row 3 col 3 (previously mis-snapped to (2,3)!)
            ((594, 1036), (3, 4)),  # backline row 3 col 4 (previously mis-snapped to (2,4)!)
        ]
        for (bar_x, bar_y), expected_rc in live_samples:
            row, col, _, _ = BoardReader._nearest_hex(bar_x + 30, bar_y + HEALTH_BAR_TO_BODY_DY)
            self.assertEqual(
                (row, col),
                expected_rc,
                f"bar=({bar_x},{bar_y}) snapped to ({row},{col}), expected {expected_rc}",
            )


if __name__ == "__main__":
    unittest.main()
