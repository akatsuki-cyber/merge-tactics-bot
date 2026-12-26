import os
import tempfile
import unittest

from utils.overnight_runner import (
    build_bot_command,
    parse_args,
    parse_battery_dumpsys,
    stop_requested,
)


class TestOvernightRunner(unittest.TestCase):
    def test_parse_battery_dumpsys_level_and_temp(self):
        sample = """
        Current Battery Service state:
          AC powered: false
          USB powered: true
          level: 78
          scale: 100
          temperature: 345
        """
        level, temp_c = parse_battery_dumpsys(sample)
        self.assertEqual(level, 78)
        self.assertAlmostEqual(temp_c, 34.5)

    def test_build_bot_command_propagates_all_flags(self):
        args = parse_args([
            "--planner", "search",
            "--transport", "scrcpy",
            "--ruler", "spirit_empress",
            "--no-search",
            "--no-record",
            "--no-collect",
            "--min-battery", "20",
            "--max-temp", "41.5",
        ])
        cmd = build_bot_command(args, python_exe="py.exe", bot_script="bot.py")
        self.assertEqual(
            cmd,
            [
                "py.exe",
                "-u",
                "bot.py",
                "--planner", "search",
                "--transport", "scrcpy",
                "--ruler", "spirit_empress",
                "--no-search",
                "--no-record",
            ],
        )
        self.assertNotIn("--collect-dataset", cmd)
        self.assertEqual(args.min_battery, 20)
        self.assertAlmostEqual(args.max_temp, 41.5)

    def test_stop_requested_detects_flag_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            flag = os.path.join(tmp, ".stop")
            self.assertFalse(stop_requested(flag))
            with open(flag, "w", encoding="utf-8") as f:
                f.write("stop")
            self.assertTrue(stop_requested(flag))


if __name__ == "__main__":
    unittest.main()
