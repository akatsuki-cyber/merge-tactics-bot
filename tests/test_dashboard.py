"""Headless unit tests for decoupled dashboard command validation and log parsing."""

import os
import tempfile
import unittest

import dashboard


class TestDashboardHelpers(unittest.TestCase):
    def test_build_bot_command_validates_allowlists(self):
        cmd = dashboard.build_bot_command(
            planner="expectimax",
            transport="scrcpy",
            ruler="royale_king",
            matches_choice="5",
            record_flight=False,
            collect_dataset=True,
            auto_search=False,
        )
        self.assertIn("--planner", cmd)
        self.assertIn("expectimax", cmd)
        self.assertIn("--transport", cmd)
        self.assertIn("scrcpy", cmd)
        self.assertIn("--matches", cmd)
        self.assertIn("5", cmd)
        self.assertIn("--no-record", cmd)
        self.assertIn("--collect-dataset", cmd)
        self.assertIn("--no-search", cmd)

        # Injection / invalid values must fail strictly
        with self.assertRaises(ValueError):
            dashboard.build_bot_command(planner="expectimax && calc.exe")
        with self.assertRaises(ValueError):
            dashboard.build_bot_command(transport="bad_mode")
        with self.assertRaises(ValueError):
            dashboard.build_bot_command(matches_choice="999")

    def test_build_audit_command_validates_range(self):
        cmd = dashboard.build_audit_command(last_matches=5)
        self.assertTrue(cmd[-2:] == ["--last", "5"])
        with self.assertRaises(ValueError):
            dashboard.build_audit_command(last_matches=0)

    def test_parse_matches_log_computes_kpis(self):
        sample = (
            "2026-12-25 16:13:37 | ruler=Royale King | place=4 | mod=ultimo_esfuerzo | dur=185s | R4 | 2*+=5 3*=0\n"
            "2026-12-25 16:23:57 | ruler=Royale King | place=1 | mod=orbes_por_doquier | dur=178s | R3 | 2*+=1 3*=0\n"
            "2026-12-25 16:32:02 | ruler=Royale King | place=2 | mod=invita_la_casa | dur=300s | R6 | 2*+=9 3*=5\n"
        )
        with tempfile.TemporaryDirectory() as tmp:
            log_path = os.path.join(tmp, "matches.log")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(sample)
            res = dashboard.parse_matches_log(log_path, limit=15)
            self.assertEqual(res["total"], 3)
            self.assertEqual(res["top1"], 1)
            self.assertEqual(res["top2"], 2)
            self.assertAlmostEqual(res["avg_place"], (4 + 1 + 2) / 3.0, places=3)
            # Most recent match first
            self.assertEqual(res["rows"][0]["place"], 2)
            self.assertEqual(res["rows"][0]["stars"], "9/5")

    def test_check_prerequisites_returns_expected_items(self):
        checks = dashboard.check_prerequisites()
        labels = {c.label for c in checks}
        self.assertIn("Python (.venv)", labels)
        self.assertIn("ADB / Appareil USB", labels)
        self.assertIn("Templates OpenCV", labels)


if __name__ == "__main__":
    unittest.main()
