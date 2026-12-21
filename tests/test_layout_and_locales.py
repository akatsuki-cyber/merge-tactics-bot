"""Unit tests for Lot C: relative coordinate helpers and multi-language registry."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.board_layout import (
    BASE_HEIGHT,
    BASE_WIDTH,
    ELIXIR_RECT,
    SHOP_CENTERS,
    scale_point,
    scale_rect,
    to_normalized_point,
)
from config.locales import DEFAULT_LOCALE, LOCALES, get_locale


class LayoutAndLocalesTests(unittest.TestCase):
    def test_scaling_identity_and_proportional_resolutions(self):
        x, y = SHOP_CENTERS[0]
        self.assertEqual(scale_point(x, y, BASE_WIDTH, BASE_HEIGHT), (x, y))
        self.assertEqual(scale_rect(ELIXIR_RECT, BASE_WIDTH, BASE_HEIGHT), ELIXIR_RECT)

        nx, ny = to_normalized_point(450, 800)
        self.assertAlmostEqual(nx, 0.5)
        self.assertAlmostEqual(ny, 0.5)

        self.assertEqual(scale_point(450, 800, 1080, 1920), (540, 960))
        self.assertEqual(scale_point(450, 800, 720, 1280), (360, 640))

    def test_locales_registry(self):
        self.assertEqual(DEFAULT_LOCALE, "es")
        self.assertTrue(LOCALES["es"].calibrated)
        self.assertEqual(get_locale("es").play_button, "Batalla")
        self.assertEqual(get_locale("en").play_button, "Battle")
        self.assertEqual(get_locale("fr").sell_button, "Vendre")
        with self.assertRaises(ValueError):
            get_locale("de")


if __name__ == "__main__":
    unittest.main(verbosity=2)
