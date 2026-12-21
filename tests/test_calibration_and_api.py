"""Unit tests for Lot E: utils.calibrate_lab and utils.cr_api_sync."""

import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.calibrate_lab import _demo_records, calibrate_records, render_calibration
from utils.cr_api_sync import (
    extract_trophy_deltas,
    fetch_battlelog,
    infer_place_from_trophy_delta,
    normalize_tag,
)


class CalibrationAndApiTests(unittest.TestCase):
    def test_calibrate_demo_records_outputs_metrics(self):
        rep = calibrate_records(_demo_records(), sim_trials=5)
        self.assertEqual(rep["n"], 2)
        self.assertIsNotNone(rep["accuracy"])
        self.assertIsNotNone(rep["mae_dmg"])
        self.assertIn("CALIBRATION SIM-TO-REAL", render_calibration(rep))

    def test_cr_api_helpers_with_mock_opener(self):
        self.assertEqual(normalize_tag("#abc12"), "%23ABC12")
        payload = [
            {"battleTime": "20261221T020000.000Z", "type": "autoChess", "team": [{"trophyChange": 30}]},
            {"battleTime": "20261221T014500.000Z", "type": "autoChess", "team": [{"trophyChange": -10}]},
        ]

        class _Resp:
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return json.dumps(payload).encode("utf-8")

        raw = fetch_battlelog("#abc12", token="test-token", opener=lambda req, timeout=10.0: _Resp())
        rows = extract_trophy_deltas(raw)
        self.assertEqual(len(rows), 2)
        self.assertEqual(infer_place_from_trophy_delta(rows[0]["trophy_change"]), 1)
        self.assertEqual(infer_place_from_trophy_delta(rows[1]["trophy_change"]), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
