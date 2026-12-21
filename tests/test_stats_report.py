"""
Unit tests for utils/stats_report.py and live RunState.match_summary() round-trip.

Run with:
    python tests/test_stats_report.py
"""

import csv
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.strategy import RunState
from utils.stats_report import (
    DEMO_LINES,
    compute_diagnostics,
    export_csv,
    filter_matches,
    load_matches,
    parse_match_line,
    render_report,
)


class StatsReportTests(unittest.TestCase):
    def test_round_trip_from_real_run_state(self):
        state = RunState(round_num=6, current_hp=3, loss_bonuses=2)
        state.buy("mega_knight", cost=4)
        state.buy("mega_knight", cost=4)
        state.buy("pekka", cost=3)
        state.buy("pekka", cost=3)
        state.buy("valkyrie", cost=3)
        state.buy("valkyrie", cost=3)
        state.buy("valkyrie", cost=3)
        state.buy("valkyrie", cost=3)
        state.total_sells = 7
        state.total_orbs = 6
        state.total_board_moves = 4
        state.rewards_taken = ["extra_elixir", "troop_copy:valkyrie", "team_size"]

        summary = state.match_summary("Royale King (Roi Royal)")
        raw_line = f"2026-12-16 03:35:00 | {summary}"
        rec = parse_match_line(raw_line)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.ruler, "Royale King (Roi Royal)")
        self.assertEqual(rec.round_num, 6)
        self.assertEqual(rec.hp, 3)
        self.assertEqual(rec.max_hp, 10)
        self.assertEqual(rec.loss_bonuses, 2)
        self.assertEqual(rec.buys, 8)
        self.assertEqual(rec.sells, 7)
        self.assertEqual(rec.orbs, 6)
        self.assertEqual(rec.board_moves, 4)
        self.assertEqual(rec.stars_2plus, 3)
        self.assertEqual(rec.stars_3plus, 1)
        self.assertIn("ace(2)", rec.synergies)
        self.assertEqual(rec.rewards, ["extra_elixir", "troop_copy:valkyrie", "team_size"])
        self.assertEqual(
            dict((n, (c, s)) for n, c, s in rec.roster),
            {"mega_knight": (2, 2), "pekka": (2, 2), "valkyrie": (4, 3)},
        )

    def test_parse_empty_lists_and_optional_place(self):
        line = (
            "2026-12-16 04:00:00 | ruler=Standard | place=1 | dur=180s | R4 | "
            "hp=8/10 | loss_bonuses=0 | buys=0 sells=0 | orbs=1 board_moves=0 | "
            "2*+=0 3*=0 | syns=none | rewards=none | roster: nothing bought yet"
        )
        rec = parse_match_line(line)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.place, 1)
        self.assertEqual(rec.synergies, [])
        self.assertEqual(rec.rewards, [])
        self.assertEqual(rec.roster, [])

    def test_filters_and_file_loading(self):
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "matches.log")
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("# comment line\n")
                for ln in DEMO_LINES:
                    f.write(ln + "\n")
                f.write(
                    "2026-12-17 10:00:00 | ruler=Standard | dur=200s | R5 | hp=1/10 | "
                    "loss_bonuses=0 | buys=14 sells=3 | orbs=4 board_moves=2 | "
                    "2*+=3 3*=0 | syns=['clan(2)'] | rewards=['extra_elixir'] | "
                    "roster: valkyrie x2 (2*)\n"
                )

            all_recs = load_matches(log_path)
            self.assertEqual(len(all_recs), 7)
            self.assertEqual(len(load_matches(log_path, ruler="standard")), 1)
            self.assertEqual(len(load_matches(log_path, since="2026-12-17")), 1)
            self.assertEqual(len(load_matches(log_path, last=3)), 3)

            # CSV export round-trip
            csv_path = os.path.join(td, "out.csv")
            export_csv(all_recs, csv_path)
            with open(csv_path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 7)
            self.assertEqual(rows[-1]["ruler"], "Standard")

    def test_diagnostics_and_report_rendering(self):
        # Empty report renders gracefully
        empty_txt = render_report([])
        self.assertIn("Aucun match enregistre", empty_txt)

        # Healthy demo records produce OK diagnostic + trend section (6 matches)
        demo_recs = [parse_match_line(ln) for ln in DEMO_LINES]
        with tempfile.TemporaryDirectory() as empty_unk:
            diags = compute_diagnostics(demo_recs, unknown_dir=empty_unk)
            self.assertEqual(len(diags), 1)
            self.assertTrue(diags[0].startswith("[OK]"))

            report = render_report(demo_recs, source_label="DEMO", unknown_dir=empty_unk)
            self.assertIn("1. VUE D'ENSEMBLE", report)
            self.assertIn("2. PROGRESSION", report)
            self.assertIn("3. SYNERGIES, TROUPES & RECOMPENSES", report)
            self.assertIn("4. DIAGNOSTICS AUTOMATIQUES", report)
            self.assertIn("5. DERNIERS MATCHS", report)

        # Unhealthy match triggers actionable alerts
        bad_line = (
            "2026-12-16 05:00:00 | ruler=Royale King | dur=120s | R3 | hp=1/10 | "
            "loss_bonuses=1 | buys=5 sells=0 | orbs=0 board_moves=0 | 2*+=1 3*=0 | "
            "syns=none | rewards=['unknown'] | roster: archer x1 (1*)"
        )
        bad_rec = parse_match_line(bad_line)
        with tempfile.TemporaryDirectory() as empty_unk:
            alerts = compute_diagnostics([bad_rec], unknown_dir=empty_unk)
            joined = "\n".join(alerts)
            self.assertIn("[QUETE]", joined)
            self.assertIn("[ORBES]", joined)
            self.assertIn("[VENTES]", joined)
            self.assertIn("[FUSIONS]", joined)


if __name__ == "__main__":
    unittest.main(verbosity=2)
