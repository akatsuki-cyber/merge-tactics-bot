"""
Read the live Merge Tactics board from a screenshot.

The deploy phase is the only moment where decisions matter: it shows the three
shop cards and the elixir balance. This module turns a screenshot into that
state so the strategy can decide, and keeps the vision details (SIFT card
recognition, colour masks) in one place.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import glob
import logging
import os

import cv2
import numpy as np

from config.board_layout import (
    ARENA_RECT,
    BENCH_CELLS,
    BENCH_EMPTY_WOOD_THRESHOLD,
    BENCH_SLOT_RECTS,
    COST_BADGES,
    ELIXIR_RECT,
    HEALTH_BAR_TO_BODY_DY,
    ITEM_TRAY_RECT,
    MERGE_ARROW_BADGES,
    MERGE_ARROW_HSV_HIGH,
    MERGE_ARROW_HSV_LOW,
    MERGE_ARROW_MIN_PIXELS,
    MODIFIER_BANNER_RECT,
    MODIFIER_SEARCH_RECT,
    MODIFIER_TEMPLATE_DIR,
    MODIFIER_TM_THRESHOLD,
    ORB_ARENA_RECT,
    ORB_DEDUP_RADIUS,
    ORB_MAX_ASPECT,
    ORB_MAX_DIAMETER,
    ORB_MIN_ASPECT,
    ORB_MIN_DIAMETER,
    ORB_MIN_FILL,
    ORB_RANGES,
    PHASE_LABELS,
    PHASE_LABEL_RECT,
    PHASE_THRESHOLD,
    PLAYER_BENCH_BAR_RECT,
    PLAYER_BOARD_BAR_RECT,
    PLAYER_HEX_ROWS,
    QUEST_BLUE_HIGH,
    QUEST_BLUE_LOW,
    QUEST_GOLD_HIGH,
    QUEST_GOLD_LOW,
    QUEST_GOLD_MIN_RATIO,
    QUEST_ICON_CENTER,
    QUEST_ICON_CORE_RECT,
    QUEST_ICON_RECT,
    QUEST_ICON_THRESHOLD,
    REWARD_ICON_RECTS,
    REWARD_ICON_THRESHOLD,
    REWARD_PANEL_CLOSE_RECT,
    REWARD_PANEL_THRESHOLD,
    REWARD_TEMPLATE_DIR,
    SHOP_CENTERS,
    SHOP_TILES,
    STAR_BRONZE_HIGH_1,
    STAR_BRONZE_HIGH_2,
    STAR_BRONZE_LOW_1,
    STAR_BRONZE_LOW_2,
    STAR_COOL_SILVER_HIGH,
    STAR_COOL_SILVER_LOW,
    STAR_GOLD_HIGH,
    STAR_GOLD_LOW,
    STAR_PEARL_HIGH_1,
    STAR_PEARL_HIGH_2,
    STAR_PEARL_LOW_1,
    STAR_PEARL_LOW_2,
    STAR_SILVER_HIGH,
    STAR_SILVER_LOW,
    UNIT_PANEL_MIN_CORR,
    UNIT_PANEL_MIN_INLIERS,
    UNIT_PANEL_RECT,
)
from config.unit_costs import unit_costs
from core.card_identifier import CardIdentifier, load_art_library
from core.yolo_vision import OOD_CLASS_NAMES, ShopCardClassifier, ZeroTapPerception

logger = logging.getLogger(__name__)

# Files of the reward template folder that mark the UI instead of a reward
REWARD_MARKERS = ("quest_icon", "panel_close")


@dataclass(frozen=True)
class ShopCard:
    name: str
    cost: int
    center: tuple
    is_merge: bool = False


@dataclass(frozen=True)
class DetectedUnit:
    """A friendly troop detected visually via its health bar and star badge."""
    x: int
    y: int
    star: int
    bar_x: int
    bar_y: int
    row: int = None
    col: int = None
    slot_idx: int = None


@dataclass
class BoardState:
    phase: str = None
    elixir: int = None
    hp: int = None
    cards: list = field(default_factory=list)
    own_units: int = 0


class BoardReader:
    def __init__(self, image_processor, identifier=None, perception=None, shop_classifier=None):
        self.image_processor = image_processor
        self._custom_identifier = identifier is not None
        self.identifier = identifier or CardIdentifier(load_art_library())
        self.perception = perception if perception is not None else ZeroTapPerception()
        if shop_classifier is False:
            self.shop_classifier = None
        elif shop_classifier is not None:
            self.shop_classifier = shop_classifier
        elif self._custom_identifier:
            # Preserve exact mock/custom identifier behavior in unit tests!
            self.shop_classifier = None
        else:
            self.shop_classifier = ShopCardClassifier()
        self._label_templates = {}
        for phase, path in PHASE_LABELS.items():
            template = cv2.imread(path)
            if template is not None:
                self._label_templates[phase] = template
            else:
                logger.warning(f"[BOARD] phase label missing: {path}")
        self._reward_icons = {}
        self._reward_markers = {}
        for path in sorted(glob.glob(os.path.join(REWARD_TEMPLATE_DIR, "*.png"))):
            name = os.path.splitext(os.path.basename(path))[0]
            template = cv2.imread(path)
            if template is None:
                logger.warning(f"[BOARD] reward template missing: {path}")
                continue
            if name in REWARD_MARKERS:
                self._reward_markers[name] = template
            else:
                self._reward_icons[name] = template
        self._reward_sift = CardIdentifier(self._reward_icons) if self._reward_icons else None
        # Load ruler portrait templates (e.g. templates/rulers/dagger_duchess.png)
        self._ruler_icons = {}
        for path in sorted(glob.glob(os.path.join("templates", "rulers", "*.png"))):
            name = os.path.splitext(os.path.basename(path))[0]
            tpl = cv2.imread(path)
            if tpl is not None:
                self._ruler_icons[name] = tpl
        self._ruler_sift = CardIdentifier(self._ruler_icons, nfeatures=220) if self._ruler_icons else None
        # Load R1 match modifier hexagonal emblems (templates/modifiers/*.png)
        self._modifier_icons = {}
        for path in sorted(glob.glob(os.path.join(MODIFIER_TEMPLATE_DIR, "*.png"))):
            name = os.path.splitext(os.path.basename(path))[0]
            tpl = cv2.imread(path)
            if tpl is not None:
                self._modifier_icons[name] = tpl
        self._modifier_sift = (
            CardIdentifier(self._modifier_icons, nfeatures=300) if self._modifier_icons else None
        )
        self._shop_pool = ThreadPoolExecutor(max_workers=3)

    def phase(self, screen):
        """Return 'deploy', 'battle' or None"""
        if screen is None:
            return None
        x0, y0, x1, y1 = PHASE_LABEL_RECT
        roi = screen[y0:y1, x0:x1]
        best_phase, best_score = None, 0.0
        for phase, template in self._label_templates.items():
            if roi.shape[0] < template.shape[0] or roi.shape[1] < template.shape[1]:
                continue
            res = cv2.matchTemplate(roi, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, _ = cv2.minMaxLoc(res)
            if score > best_score:
                best_phase, best_score = phase, score
        return best_phase if best_score >= PHASE_THRESHOLD else None

    @staticmethod
    def _brighten(tile):
        """Lift a dimmed shop tile back to full contrast (CLAHE on lightness)

        The game dims the shop while a round is running, and the dimming costs
        the card identifier most of its matching points.
        """
        lab = cv2.cvtColor(tile, cv2.COLOR_BGR2LAB)
        lightness, a, b = cv2.split(lab)
        lightness = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4)).apply(lightness)
        return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)

    def _has_merge_arrow(self, screen, index):
        """True if shop card `index` displays the neon-green merge arrow (top-right).

        The game itself marks every card that merges with any unit on our board
        or bench — including starter troops, quest rewards, and Pandora bench
        transformations that the bot never bought itself.
        """
        if screen is None or index >= len(MERGE_ARROW_BADGES):
            return False
        y0, y1, x0, x1 = MERGE_ARROW_BADGES[index]
        roi = screen[y0:y1, x0:x1]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, MERGE_ARROW_HSV_LOW, MERGE_ARROW_HSV_HIGH)
        return int((mask > 0).sum()) >= MERGE_ARROW_MIN_PIXELS

    def _identify_shop_slot(self, screen, index):
        """Identify one shop tile (called in parallel across all 3 shop slots)."""
        y0, y1, x0, x1 = SHOP_TILES[index]
        tile = screen[y0:y1, x0:x1]
        name, _ = self.identifier.identify(tile)
        if name is None:
            name, _ = self.identifier.identify(self._brighten(tile))
        if name is None:
            return None
        cost = self._read_cost(screen, index) or unit_costs.get(name)
        if cost is None:
            return None
        return ShopCard(
            name=name,
            cost=cost,
            center=SHOP_CENTERS[index],
            is_merge=self._has_merge_arrow(screen, index),
        )

    def shop_cards(self, screen):
        """Identify the three shop cards (`< 2 ms` via ShopCardClassifier ONNX + SIFT fallback)."""
        if screen is None:
            return []

        n_slots = len(SHOP_TILES)
        s_clf = getattr(self, "shop_classifier", None)
        if (
            s_clf is not None
            and getattr(s_clf, "ready", False)
            and isinstance(screen, np.ndarray)
            and screen.ndim >= 2
            and screen.shape[0] >= 100
        ):
            preds = s_clf.classify_tiles(screen, SHOP_TILES)
            resolved = [None] * n_slots
            fallback_slots = []
            for idx in range(n_slots):
                pred = preds[idx] if idx < len(preds) else None
                if pred is None:
                    fallback_slots.append(idx)
                    continue
                name, conf, margin = pred
                cost_read = self._read_cost(screen, idx)
                if name in OOD_CLASS_NAMES:
                    if conf >= s_clf.empty_skip_conf and cost_read is None:
                        continue  # confirmed empty/non-shop slot -> 0 ms SIFT!
                    fallback_slots.append(idx)
                    continue
                base_cost = unit_costs.get(name)
                cost_ok = (cost_read is None) or (base_cost is not None and cost_read == base_cost)
                if conf >= s_clf.min_conf and margin >= s_clf.min_margin and cost_ok and base_cost is not None:
                    resolved[idx] = ShopCard(
                        name=name,
                        cost=cost_read or base_cost,
                        center=SHOP_CENTERS[idx],
                        is_merge=self._has_merge_arrow(screen, idx),
                    )
                else:
                    fallback_slots.append(idx)

            if fallback_slots:
                if len(fallback_slots) == 1:
                    idx0 = fallback_slots[0]
                    resolved[idx0] = self._identify_shop_slot(screen, idx0)
                else:
                    futs = [
                        (idx, self._shop_pool.submit(self._identify_shop_slot, screen, idx))
                        for idx in fallback_slots
                    ]
                    for idx, fut in futs:
                        resolved[idx] = fut.result()
            return [c for c in resolved if c is not None]

        futures = [
            self._shop_pool.submit(self._identify_shop_slot, screen, idx)
            for idx in range(n_slots)
        ]
        return [card for card in (f.result() for f in futures) if card is not None]

    def _read_cost(self, screen, index):
        """Read the elixir cost badge of a shop card (digits are 1-5, so one glyph)"""
        y0, y1, x0, x1 = COST_BADGES[index]
        badge = screen[y0:y1, x0:x1]
        if badge.size == 0:
            return None
        # Cost digits are ~21px tall, much smaller than the elixir ones (~40px);
        # the badge corner also overlaps card art, so keep the digit-sized masks.
        glyphs = [
            glyph
            for glyph in self.image_processor.extract_glyphs(badge)
            if 15 <= glyph.shape[0] <= 28 and glyph.shape[1] <= 22
        ]
        if not glyphs:
            return None
        # The badge crop can still catch a sliver of bright card art; the digit
        # is the largest remaining blob, so it wins the tie.
        glyph = max(glyphs, key=lambda g: g.shape[0] * g.shape[1])
        value = self.image_processor.recognise_glyphs([glyph])
        return value if value in (1, 2, 3, 4, 5) else None

    def orbs(self, screen):
        """Centres of the elixir orbs lying on the arena.

        Scans the full arena box across all orb hue bands and merges nearby
        hits so each orb is returned once.
        """
        if screen is None:
            return []
        x0, y0, x1, y1 = ORB_ARENA_RECT
        roi = screen[y0:y1, x0:x1]
        if roi.size == 0:
            return []
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        kernel = np.ones((3, 3), np.uint8)
        found = []
        for band in ORB_RANGES:
            mask = cv2.inRange(hsv, band["low"], band["high"])
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            count, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
            for i in range(1, count):
                x, y, w, h, area = stats[i]
                if not (ORB_MIN_DIAMETER <= w <= ORB_MAX_DIAMETER
                        and ORB_MIN_DIAMETER <= h <= ORB_MAX_DIAMETER):
                    continue
                if area < ORB_MIN_FILL * w * h:
                    continue
                if not ORB_MIN_ASPECT <= w / h <= ORB_MAX_ASPECT:
                    continue
                cx = int(centroids[i][0]) + x0
                cy = int(centroids[i][1]) + y0
                if all(abs(cx - fx) >= ORB_DEDUP_RADIUS or abs(cy - fy) >= ORB_DEDUP_RADIUS for fx, fy in found):
                    found.append((cx, cy))
        return found

    def own_units(self, screen):
        """Count the troops standing on our half of the arena via their health bars"""
        if screen is None:
            return 0
        x0, y0, x1, y1 = ARENA_RECT
        hsv = cv2.cvtColor(screen[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (95, 140, 160), (110, 255, 255))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        units = 0
        for i in range(1, count):
            _, _, w, h, area = stats[i]
            # The bar is ~66x17 including the star badge and the level box.
            if 30 <= w <= 90 and 8 <= h <= 22 and area >= 200:
                units += 1
        return units

    def player_hp(self, screen):
        """Read our ruler's exact current HP (1..10) from the top player bar.

        Locates our unique bright cyan-blue HP bar (opponents use red bars) in
        the top strip, then reads the crisp white HP digit at the right end of
        its black track using the glyph matcher, falling back to bar width ratio.
        """
        if screen is None:
            return None
        h, w = screen.shape[:2]
        y0 = int(h * 0.080)
        y1 = max(y0 + 3, int(h * 0.086))
        band = cv2.cvtColor(screen[y0:y1, :], cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(band, (94, 95, 180), (106, 255, 255))
        col_cyan = cyan.mean(axis=0) > 100

        runs, start = [], None
        for x, ok in enumerate(col_cyan):
            if ok and start is None:
                start = x
            elif not ok and start is not None:
                runs.append((start, x))
                start = None
        if start is not None:
            runs.append((start, w))
        if not runs:
            return None

        cx0, cx1 = max(runs, key=lambda r: r[1] - r[0])
        cyan_w = cx1 - cx0

        v_col = band[:, :, 2].mean(axis=0)
        tx1 = min(w - 1, cx1 + 2)
        while tx1 < w and v_col[tx1] < 55:
            tx1 += 1

        # 1. Exact white-digit OCR inside the black HP badge right at tx1
        scale = h / 1600.0
        dy0 = max(0, int(y0 - 20 * scale))
        dy1 = min(h, int(y1 + 10 * scale))
        dx0 = max(0, int(tx1 - 6 * scale))
        dx1 = min(w, int(tx1 + 38 * scale))
        digit_roi = screen[dy0:dy1, dx0:dx1]
        if digit_roi.size > 0:
            hsv_d = cv2.cvtColor(digit_roi, cv2.COLOR_BGR2HSV)
            wmask = cv2.inRange(hsv_d, (0, 0, 185), (180, 75, 255))
            cnt, _, stats, _ = cv2.connectedComponentsWithStats(wmask, 8)
            min_h = max(6, int(11 * scale))
            max_h = int(32 * scale)
            min_w = max(2, int(4 * scale))
            boxes = sorted(
                [
                    (x, y, bw, bh)
                    for i in range(1, cnt)
                    for x, y, bw, bh, area in [stats[i]]
                    if min_h <= bh <= max_h
                    and min_w <= bw <= int(24 * scale)
                    and area >= int(25 * scale * scale)
                ],
                key=lambda b: b[0],
            )
            if 1 <= len(boxes) <= 2:
                glyphs = [wmask[y:y + bh, x:x + bw] for x, y, bw, bh in boxes]
                val = self.image_processor.recognise_glyphs(glyphs)
                if val is not None and 1 <= val <= 10:
                    return val

        # 2. Fallback: cyan bar width ratio relative to full track width
        track_w = max(cyan_w, tx1 - cx0)
        if track_w >= int(w * 0.16):
            ratio = cyan_w / float(track_w)
            return 10 if ratio >= 0.93 else max(1, min(9, int(round(ratio * 10.5))))
        return None

    def all_players_hp(self, screen):
        """Read all 4 players' HP `[hp0, hp1, hp2, hp3]` and `self_slot` from the top bar (< 2 ms).

        Eliminated players (grey desaturated cards / no HP bar) read as `0`.
        Returns `(hps_list, self_slot)` or `(None, None)` if top bar is absent.
        """
        if screen is None:
            return None, None
        h, w = screen.shape[:2]
        cw = w // 4
        if cw < 40:
            return None, None
        y0 = int(h * 0.080)
        y1 = max(y0 + 3, int(h * 0.086))
        band = cv2.cvtColor(screen[y0:y1, :], cv2.COLOR_BGR2HSV)
        band_h = max(10, int(h * 0.095))
        full_top = cv2.cvtColor(screen[0:band_h, :], cv2.COLOR_BGR2HSV)

        hps = []
        self_slot = None
        best_cyan_px = 0
        for i in range(4):
            x0, x1 = i * cw, (i + 1) * cw
            strip = band[:, x0:x1]
            cyan = cv2.inRange(strip, (94, 95, 180), (106, 255, 255))
            red = (
                cv2.inRange(strip, (0, 120, 140), (10, 255, 255))
                | cv2.inRange(strip, (168, 120, 140), (180, 255, 255))
            )
            c_cols = cyan.mean(axis=0) > 100
            r_cols = red.mean(axis=0) > 100
            c_w = int(c_cols.sum())
            r_w = int(r_cols.sum())
            if c_w > best_cyan_px and c_w >= 8:
                best_cyan_px = c_w
                self_slot = i

            # Check dead desaturated portrait
            card = full_top[:, x0:x1]
            inner = card[int(band_h * 0.20) : int(band_h * 0.80), int(cw * 0.22) : int(cw * 0.78)]
            is_dead = (
                inner.size > 0
                and float(inner[:, :, 1].mean()) < 38.0
                and float(inner[:, :, 2].mean()) < 135.0
            )
            if is_dead:
                hps.append(0)
                continue

            bar_w = max(c_w, r_w)
            if bar_w < 6:
                hps.append(0)
                continue
            # Full HP track inside each 225px quarter-slot is ~165px wide (~0.73 * cw)
            track_ref = max(1.0, cw * 0.73)
            ratio = min(1.0, bar_w / track_ref)
            est_hp = 10 if ratio >= 0.90 else max(1, min(9, int(round(ratio * 10.2))))
            hps.append(est_hp)

        if self_slot is None:
            return None, None
        # Refine self HP with exact digit OCR from `player_hp()`
        exact_self = self.player_hp(screen)
        if exact_self is not None:
            hps[self_slot] = exact_self
        return hps, self_slot

    def read(self, screen):
        """Full board state of the current screenshot"""
        return BoardState(
            phase=self.phase(screen),
            elixir=self.image_processor.read_elixir(screen, list(ELIXIR_RECT), force=True),
            hp=self.player_hp(screen),
            cards=self.shop_cards(screen),
            own_units=self.own_units(screen),
        )

    @staticmethod
    def _match(screen, template, rect=None):
        """Best (score, centre) of a template in a screen region"""
        if screen is None or template is None:
            return 0.0, None
        x0 = y0 = 0
        region = screen
        if rect is not None:
            x0, y0, x1, y1 = rect
            region = screen[y0:y1, x0:x1]
        if region.shape[0] < template.shape[0] or region.shape[1] < template.shape[1]:
            return 0.0, None
        res = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        centre = (loc[0] + x0 + template.shape[1] // 2, loc[1] + y0 + template.shape[0] // 2)
        return float(score), centre

    def quest_icon(self, screen):
        """Centre of the quest icon when a reward is ready to claim, or None.

        Uses digit-independent golden sunburst vs sky-blue circle detection
        (works for every milestone text: 3/6, 4/6, 5/6, 6/9, 7/9, 8/9, 9/9),
        with template matching as a secondary check.
        """
        if screen is None:
            return None
        x0, y0, x1, y1 = QUEST_ICON_CORE_RECT
        roi = screen[y0:y1, x0:x1]
        if roi.size > 0:
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            gold_ratio = float((cv2.inRange(hsv, QUEST_GOLD_LOW, QUEST_GOLD_HIGH) > 0).mean())
            blue_ratio = float((cv2.inRange(hsv, QUEST_BLUE_LOW, QUEST_BLUE_HIGH) > 0).mean())
            if gold_ratio >= QUEST_GOLD_MIN_RATIO and gold_ratio > blue_ratio:
                return QUEST_ICON_CENTER

        score, centre = self._match(
            screen, self._reward_markers.get("quest_icon"), QUEST_ICON_RECT
        )
        return centre if score >= QUEST_ICON_THRESHOLD else None

    def reward_panel_open(self, screen):
        """True while the two-reward quest panel covers the board"""
        score, _ = self._match(
            screen, self._reward_markers.get("panel_close"), REWARD_PANEL_CLOSE_RECT
        )
        return score >= REWARD_PANEL_THRESHOLD

    def reward_options(self, screen):
        """Reward id of each row of the open panel, None for an unknown icon.

        Tries fast template matching first, then falls back to scale-invariant
        SIFT against both the static reward templates (handles glowing/pulsing
        icons) and the troop art library (recognises troop-copy rewards).
        """
        if screen is None:
            return []
        options = []
        for rect in REWARD_ICON_RECTS:
            best, best_score = None, REWARD_ICON_THRESHOLD
            for name, template in self._reward_icons.items():
                score, _ = self._match(screen, template, rect)
                if score >= best_score:
                    best, best_score = name, score

            if best is None:
                x0, y0, x1, y1 = rect
                crop = screen[y0:y1, x0:x1]
                if crop.size > 0:
                    # 1. Scale-invariant match against static reward icons
                    if self._reward_sift is not None:
                        sift_name, _ = self._reward_sift.identify(
                            crop, min_inliers=10, min_corr=0.45
                        )
                        if sift_name is not None:
                            best = sift_name
                    # 2. Troop portrait match (e.g. 1/2/3-star copy of a board troop)
                    if best is None:
                        troop_name, _ = self.identifier.identify(
                            crop, min_inliers=12, min_corr=0.45
                        )
                        if troop_name is not None:
                            best = f"troop_copy:{troop_name}"

            # Legacy `templates/rewards/equipment.png` is a live capture of P.E.K.K.A's Sword
            if best == "equipment":
                best = "equipment_sword"
            options.append(best)
        return options

    @staticmethod
    def _nearest_hex(x, y):
        """Return (row, col, hx, hy) of the playable player hex closest to (x, y)."""
        best = None
        for r, row_cells in enumerate(PLAYER_HEX_ROWS):
            for c, (hx, hy) in enumerate(row_cells):
                d2 = (x - hx) ** 2 + (y - hy) ** 2
                if best is None or d2 < best[0]:
                    best = (d2, r, c, hx, hy)
        return best[1], best[2], best[3], best[4]

    @staticmethod
    def _classify_star(hsv_full, bar_x, bar_y, bar_h, is_enemy=False, scale=None):
        """Classify star level (1=bronze, 2=silver, 3=gold, 4=pearl-platinum) from the badge left of a health bar.

        When `is_enemy=True`, keeps extra left margin (`6px` instead of `2px`) so
        anti-aliased orange-red border pixels from red enemy bars never bleed into
        the bronze check and misclassify enemy `2*`/`3*` troops as `1*`.
        """
        h_img, w_img = hsv_full.shape[:2]
        if scale is None:
            scale = w_img / 900.0
        right_margin = 6 if is_enemy else 2
        sx0 = max(0, int(bar_x - 46 * scale))
        sx1 = max(sx0 + 1, min(w_img, int(bar_x - right_margin * scale)))
        sy0 = max(0, int(bar_y - 10 * scale))
        sy1 = min(h_img, int(bar_y + bar_h + 10 * scale))
        sp = hsv_full[sy0:sy1, sx0:sx1]
        if sp.size == 0:
            return 1

        area_scale = scale * scale
        tx0 = max(0, int(bar_x - 26 * scale))
        ty0 = max(0, int(bar_y - 5 * scale))
        ty1 = min(h_img, int(bar_y + bar_h + 2 * scale))
        sp_tight = hsv_full[ty0:ty1, tx0:sx1]

        bronze = int((cv2.inRange(sp, (6, 110, 130), (17, 255, 255)) > 0).sum())
        bronze_tight = (
            int((cv2.inRange(sp_tight, (6, 110, 130), (17, 255, 255)) > 0).sum())
            if sp_tight.size > 0
            else bronze
        )
        gold_min = 32 if is_enemy else 40
        gold_tight = (
            int((cv2.inRange(sp_tight, STAR_GOLD_LOW, STAR_GOLD_HIGH) > 0).sum())
            if sp_tight.size > 0
            else 0
        )
        # Check bronze_tight BEFORE 3* gold so golden spawn/merge halos around
        # a 1* bronze badge (e.g. bench royal_ghost: gold_tight=75, bronze_tight=60
        # vs real 3*: gold_tight=89..123, bronze_tight=2..18) never spoof a 3*,
        # while a real 3* with amber rim pixels (bt=18, gt=103) still classifies as 3*!
        if (
            bronze_tight < int(25 * area_scale)
            and gold_tight >= int(gold_min * area_scale)
            and gold_tight >= 2 * bronze_tight
        ):
            return 3
        silver = int((cv2.inRange(sp, STAR_SILVER_LOW, STAR_SILVER_HIGH) > 0).sum())

        # 4* prismatic/pearl-ivory badge check in tight star box (excludes neighbor level box
        # and equipped item glow to the left of the badge): live Season 12 Goblin 4* reads
        # ~46-50 pearl px vs 0px on 2* silver badges.
        if sp_tight.size > 0 and bronze < int(18 * area_scale):
            pearl = int(
                (
                    (cv2.inRange(sp_tight, STAR_PEARL_LOW_1, STAR_PEARL_HIGH_1) > 0)
                    | (cv2.inRange(sp_tight, STAR_PEARL_LOW_2, STAR_PEARL_HIGH_2) > 0)
                ).sum()
            )
            cool_silver = int(
                (cv2.inRange(sp_tight, STAR_COOL_SILVER_LOW, STAR_COOL_SILVER_HIGH) > 0).sum()
            )
            if pearl >= int(32 * area_scale) and pearl > cool_silver * 3:
                return 4

        if is_enemy:
            # Clear silver badge dominance beats stray warm/skin pixels on enemy bars
            if silver >= int(48 * area_scale) and silver > bronze * 1.4:
                return 2
            if bronze >= int(22 * area_scale):
                return 1
            if silver >= int(32 * area_scale):
                return 2
            return 1
        # Friendly units: check bronze BEFORE silver so light-grey armor on 1*
        # units (e.g. PEKKA 1*) never mimics a 2* silver badge!
        if bronze >= int(22 * area_scale):
            return 1
        if silver >= int(36 * area_scale):
            return 2
        return 1

    def _detect_friendly_bars(self, screen, rect):
        """Find friendly cyan-blue health bars inside `rect` -> [(gx, gy, w, h, star)]."""
        if screen is None:
            return []
        img_h, img_w = screen.shape[:2]
        x0, y0, x1, y1 = rect
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(img_w, x1), min(img_h, y1)
        if x1 <= x0 or y1 <= y0:
            return []
        scale = img_w / 900.0
        # Convert only a tight padded ROI around `rect` (enough left/vertical margin for
        # star badge classification) instead of full-frame 900x1600 BGR->HSV conversion!
        pad_l = int(52 * scale) + 2
        pad_v = int(16 * scale) + 2
        px0 = max(0, x0 - pad_l)
        py0 = max(0, y0 - pad_v)
        px1 = min(img_w, x1)
        py1 = min(img_h, y1 + pad_v)
        hsv_pad = cv2.cvtColor(screen[py0:py1, px0:px1], cv2.COLOR_BGR2HSV)
        hsv_roi = hsv_pad[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
        mask = cv2.inRange(hsv_roi, (95, 140, 160), (112, 255, 255))
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        min_w, max_w = int(32 * scale), int(95 * scale)
        min_h, max_h = max(3, int(4 * scale)), int(24 * scale)
        min_area = int(130 * scale * scale)
        bars = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if min_w <= w <= max_w and min_h <= h <= max_h and area >= min_area:
                gx, gy = x0 + x, y0 + y
                star = self._classify_star(
                    hsv_pad, gx - px0, gy - py0, h, scale=scale
                )
                bars.append((gx, gy, w, h, star))
        return bars

    def board_units(self, screen):
        """Locate every friendly troop on our half of the arena with its star level & hex.

        Runs in ~1ms with zero ADB taps using the blue health bars + bronze/silver/gold
        star badges floating directly above each unit.
        """
        units = []
        seen_hexes = set()
        for gx, gy, w, h, star in self._detect_friendly_bars(screen, PLAYER_BOARD_BAR_RECT):
            bx = gx + w // 2
            by = gy + HEALTH_BAR_TO_BODY_DY
            row, col, hx, hy = self._nearest_hex(bx, by)
            # Reject tall bench bars creeping above y=1165 (whose body lands on the
            # bench ~90px below row 3) so they never spoof a phantom row-3 board troop!
            if abs(by - hy) > 58 or abs(bx - hx) > 65:
                continue
            if (row, col) in seen_hexes:
                continue
            seen_hexes.add((row, col))
            units.append(
                DetectedUnit(x=hx, y=hy, star=star, bar_x=gx, bar_y=gy, row=row, col=col)
            )
        return units

    def bench_units_detected(self, screen):
        """Locate every friendly troop sitting on our bench with its slot index & star level."""
        by_slot = {}
        for gx, gy, w, h, star in self._detect_friendly_bars(screen, PLAYER_BENCH_BAR_RECT):
            bx = gx + w // 2
            slot_idx = min(
                range(len(BENCH_CELLS)),
                key=lambda i: abs(bx - BENCH_CELLS[i][0]),
            )
            if abs(bx - BENCH_CELLS[slot_idx][0]) <= 65:
                cx, cy = BENCH_CELLS[slot_idx]
                prev = by_slot.get(slot_idx)
                if prev is None or star > prev.star:
                    by_slot[slot_idx] = DetectedUnit(
                        x=cx, y=cy, star=star, bar_x=gx, bar_y=gy, slot_idx=slot_idx
                    )

        # Fallback: include slots flagged occupied by wood ratio if bar was occluded
        # or if a tall unit (e.g. mega_knight/pekka 2*/3*) pushed its bar slightly
        # above PLAYER_BENCH_BAR_RECT (y=1135..1180, safely below row-3 bars <=1085).
        img_w = screen.shape[1] if screen is not None else 900
        for slot_idx in self.occupied_bench_slots(screen):
            if slot_idx not in by_slot:
                cx, cy = BENCH_CELLS[slot_idx]
                high_rect = (max(0, cx - 65), 1135, min(img_w, cx + 65), 1180)
                high_bars = [
                    b for b in self._detect_friendly_bars(screen, high_rect)
                    if abs((b[0] + b[2] // 2) - cx) <= 46
                    and min(
                        range(len(BENCH_CELLS)),
                        key=lambda i: abs((b[0] + b[2] // 2) - BENCH_CELLS[i][0]),
                    ) == slot_idx
                ]
                if high_bars:
                    gx, gy, _, _, star = max(high_bars, key=lambda b: b[4])
                    by_slot[slot_idx] = DetectedUnit(
                        x=cx, y=cy, star=star, bar_x=gx, bar_y=gy, slot_idx=slot_idx
                    )
                else:
                    by_slot[slot_idx] = DetectedUnit(
                        x=cx, y=cy, star=1, bar_x=cx, bar_y=cy - 80, slot_idx=slot_idx
                    )

        return [by_slot[i] for i in sorted(by_slot)]

    def occupied_bench_slots(self, screen, wood_threshold=BENCH_EMPTY_WOOD_THRESHOLD):
        """Indices (0..4) of bench slots occupied by a troop.

        Empty wooden planks read ~89-96% uniform warm brown wood in HSV; a troop
        sitting on the slot occludes the wood, letting the seller skip empty
        slots in <1ms with zero ADB taps. Masks out the overlapping floating
        `ITEM_TRAY_RECT` corner on bench[0] so an unequipped item never spoofs
        a phantom occupied bench slot.
        """
        if screen is None:
            return []
        tx0, ty0, tx1, ty1 = ITEM_TRAY_RECT
        occupied = []
        for idx, (x0, y0, x1, y1) in enumerate(BENCH_SLOT_RECTS):
            roi = screen[y0:y1, x0:x1]
            if roi.size == 0:
                continue
            hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            wood = cv2.inRange(hsv, (6, 55, 110), (24, 175, 235)) > 0
            # Exclude pixels overlapping ITEM_TRAY_RECT (23.5% bottom-right corner of bench[0])
            ox0, oy0 = max(x0, tx0), max(y0, ty0)
            ox1, oy1 = min(x1, tx1), min(y1, ty1)
            if ox1 > ox0 and oy1 > oy0:
                valid = np.ones(wood.shape, dtype=bool)
                valid[oy0 - y0 : oy1 - y0, ox0 - x0 : ox1 - x0] = False
                wood_ratio = float(wood[valid].mean()) if valid.any() else float(wood.mean())
            else:
                wood_ratio = float(wood.mean())
            if wood_ratio < wood_threshold:
                occupied.append(idx)
        return occupied

    def identify_unit(self, screen):
        """Name of the troop in the open unit panel, or None.

        Tapping a cell opens a panel with the card portrait; SIFT identifies it
        against the art library (the same art the shop uses). No panel means the
        cell was empty.
        """
        if screen is None:
            return None
        x0, y0, x1, y1 = UNIT_PANEL_RECT
        portrait = screen[y0:y1, x0:x1]
        if portrait.size == 0:
            return None
        name, inliers = self.identifier.identify(
            portrait, min_inliers=UNIT_PANEL_MIN_INLIERS, min_corr=UNIT_PANEL_MIN_CORR
        )
        return name

    def deploy_time_ratio(self, screen):
        """Fraction (0.0..1.0) of deploy timer remaining from the bottom cyan progress bar.

        Runs in ~0.2ms and works identically across short early rounds (20s)
        and long late rounds (40s). Returns None if the bar is not visible.
        """
        if screen is None:
            return None
        h, w = screen.shape[:2]
        y0 = max(0, int(h * 0.988))
        strip = screen[y0:h, :]
        if strip.size == 0:
            return None
        hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)
        cyan = cv2.inRange(hsv, (88, 120, 160), (108, 255, 255))
        cols = np.where(cyan.mean(axis=0) > 80)[0]
        if len(cols) < 5:
            return None
        # Trace contiguous left-anchored bar run (allowing <=12px anti-alias gaps)
        # so stray bottom-right cyan UI pixels never spoof a 100% full timer!
        max_gap = max(12, int(w * 0.015))
        bar_end = int(cols[0])
        for c in cols[1:]:
            ci = int(c)
            if ci - bar_end <= max_gap:
                bar_end = ci
            else:
                break
        return float(min(1.0, (bar_end + 1) / float(w)))

    def top_bar_matchup(self, screen):
        """Detect our portrait card (cyan glow) and next LIVE opponent's card (pink glow).

        Rejects dead/eliminated opponent portraits (greyed-out/desaturated center
        or pure red elimination X) and returns `dead_slots` so `PoolTracker` can
        prune eliminated players accurately.
        Returns dict `{self_slot, self_center, opp_slot, opp_center, dead_slots}`
        or None if the top ruler strip cannot be read reliably.
        """
        if screen is None:
            return None
        h, w = screen.shape[:2]
        band_h = max(10, int(h * 0.095))
        hsv = cv2.cvtColor(screen[0:band_h, :], cv2.COLOR_BGR2HSV)
        cw = w // 4
        if cw < 40:
            return None

        scale_area = (w / 900.0) * (h / 1600.0)
        cyan_scores = []
        pink_scores = []
        dead_slots = []
        for i in range(4):
            card = hsv[:, i * cw : (i + 1) * cw]
            c_px = int((cv2.inRange(card, (90, 110, 140), (112, 255, 255)) > 0).sum())
            # Active next-opponent frame glows bright pink/magenta (H=145..179);
            # keep a narrower bright-red tail (V>=190) so dark red X/elimination
            # marks on dead cards do not masquerade as the next opponent.
            p_px = int(
                (
                    (cv2.inRange(card, (145, 110, 145), (179, 255, 255)) > 0)
                    | (cv2.inRange(card, (0, 130, 195), (8, 255, 255)) > 0)
                ).sum()
            )
            # Dead portraits are desaturated (grey) / dark in the inner portrait crop.
            y0i, y1i = int(band_h * 0.20), int(band_h * 0.80)
            x0i, x1i = int(cw * 0.22), int(cw * 0.78)
            inner = card[y0i:y1i, x0i:x1i]
            if inner.size > 0:
                mean_sat = float(inner[:, :, 1].mean())
                mean_val = float(inner[:, :, 2].mean())
                if mean_sat < 38.0 and mean_val < 135.0:
                    dead_slots.append(i)
            cyan_scores.append(c_px)
            pink_scores.append(p_px)

        self_slot = max(range(4), key=lambda i: cyan_scores[i])
        if cyan_scores[self_slot] < int(2500 * scale_area):
            return None

        # Cross-check each slot's HP bar strip (y=0.080..0.086): on live Season 12
        # frames eliminated players keep colored skulls / bright-pink Ghost Round
        # halos (mean_sat > 150!), but NEVER have a red or cyan HP bar (`bar_w == 0`).
        # Only activate when our own slot shows a real cyan HP bar (keeps synthetic
        # bar-less unit-test images backward-compatible).
        hp_y0 = int(h * 0.080)
        hp_y1 = max(hp_y0 + 3, int(h * 0.086))
        if hp_y1 <= h:
            hp_band = cv2.cvtColor(screen[hp_y0:hp_y1, :], cv2.COLOR_BGR2HSV)
            bar_widths = []
            self_cyan_w = 0
            for i in range(4):
                strip = hp_band[:, i * cw : (i + 1) * cw]
                c_w = int((cv2.inRange(strip, (94, 95, 180), (106, 255, 255)).mean(axis=0) > 100).sum())
                r_w = int(
                    (
                        (
                            cv2.inRange(strip, (0, 120, 140), (10, 255, 255))
                            | cv2.inRange(strip, (168, 120, 140), (180, 255, 255))
                        ).mean(axis=0)
                        > 100
                    ).sum()
                )
                if i == self_slot:
                    self_cyan_w = c_w
                bar_widths.append(max(c_w, r_w))
            if self_cyan_w >= 6:
                for i in range(4):
                    if i != self_slot and bar_widths[i] < 6 and i not in dead_slots:
                        dead_slots.append(i)
                dead_slots.sort()

        if self_slot in dead_slots:
            dead_slots.remove(self_slot)

        opp_candidates = [i for i in range(4) if i != self_slot and i not in dead_slots]
        opp_slot = None
        opp_is_ghost = False
        if opp_candidates:
            best_live = max(opp_candidates, key=lambda i: pink_scores[i])
            if pink_scores[best_live] >= int(2200 * scale_area):
                opp_slot = best_live

        # Lot 2 (Neal 03:55, 18:46): when 3 players are alive (1 dead slot) and the
        # bright pink next-opponent glow sits on the eliminated player, it is a Ghost Round!
        if opp_slot is None and dead_slots:
            dead_other = [i for i in dead_slots if i != self_slot]
            if dead_other:
                best_dead = max(dead_other, key=lambda i: pink_scores[i])
                if pink_scores[best_dead] >= int(2200 * scale_area):
                    opp_slot = best_dead
                    opp_is_ghost = True

        if opp_slot is None:
            return None

        cy = int(band_h * 0.48)
        return {
            "self_slot": self_slot,
            "self_center": (self_slot * cw + cw // 2, cy),
            "opp_slot": opp_slot,
            "opp_center": (opp_slot * cw + cw // 2, cy),
            "dead_slots": dead_slots,
            "opp_is_ghost": opp_is_ghost,
        }

    def enemy_units_detected(self, screen):
        """Detect enemy units on a scouted opponent board via red health bars + star badges.

        Scans the full arena grass so it works regardless of whether units appear
        on the upper or lower half when viewing an opponent's board.
        Returns list of DetectedUnit with normalized `col` (0..4) and `row`
        (0=front near center line, 1=mid, 2=back).
        """
        if screen is None:
            return []
        h, w = screen.shape[:2]
        sx, sy = w / 900.0, h / 1600.0
        # Stay strictly inside the playable grass arena (excludes enemy ruler HP bar & roofs)
        x0, y0, x1, y1 = int(155 * sx), int(560 * sy), int(745 * sx), int(1225 * sy)
        roi = screen[y0:y1, x0:x1]
        if roi.size == 0:
            return []

        pad_l = int(52 * sx) + 2
        pad_v = int(16 * sy) + 2
        px0 = max(0, x0 - pad_l)
        py0 = max(0, y0 - pad_v)
        px1 = min(w, x1)
        py1 = min(h, y1 + pad_v)
        hsv_pad = cv2.cvtColor(screen[py0:py1, px0:px1], cv2.COLOR_BGR2HSV)
        hsv_roi = hsv_pad[y0 - py0 : y1 - py0, x0 - px0 : x1 - px0]
        red1 = cv2.inRange(hsv_roi, (0, 145, 155), (8, 255, 255))
        red2 = cv2.inRange(hsv_roi, (170, 145, 155), (180, 255, 255))
        mask = red1 | red2
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

        min_w, max_w = int(32 * sx), int(90 * sx)
        # Port VIS-02 fix (4px height, 130px area) to enemy bars so thin 5px ranged bars aren't missed
        min_h, max_h = max(3, int(4 * sy)), int(18 * sy)
        min_area = int(130 * sx * sy)

        units = []
        center_y = 890.0 * sy
        grass_x0, grass_w = 155.0 * sx, 590.0 * sx
        dedup_r2 = (42.0 * sx) ** 2
        for i in range(1, count):
            rx, ry, rw, rh, area = stats[i]
            if not (min_w <= rw <= max_w and min_h <= rh <= max_h and area >= min_area):
                continue
            if rw / max(1, rh) < 2.3:
                continue
            gx, gy = x0 + rx, y0 + ry
            cx = gx + rw // 2
            cy = gy + int(HEALTH_BAR_TO_BODY_DY * sy)
            star = self._classify_star(
                hsv_pad, gx - px0, gy - py0, rh, is_enemy=True, scale=sx
            )
            col = max(0, min(4, int((cx - grass_x0) / (grass_w / 5.0))))
            dist_from_mid = abs(cy - center_y)
            row = (
                0 if dist_from_mid <= 106 * sy
                else (1 if dist_from_mid <= 183 * sy else (2 if dist_from_mid <= 260 * sy else 3))
            )
            cand = DetectedUnit(x=cx, y=cy, star=star, bar_x=gx, bar_y=gy, row=row, col=col)
            # Deduplicate fragmented/split red health bars belonging to the same troop
            dup_idx = next(
                (
                    idx for idx, existing in enumerate(units)
                    if (existing.x - cx) ** 2 + (existing.y - cy) ** 2 < dedup_r2
                ),
                None,
            )
            if dup_idx is not None:
                if cand.star > units[dup_idx].star:
                    units[dup_idx] = cand
            else:
                units.append(cand)
        return units

    def results_placement(self, screen):
        """Read exact final placement (1..4) from the gold-highlighted row on the results screen.

        Calibrated on live results screen: our player row has ~53% bright gold
        pixels vs <2% on the other 3 silver rows (~27x separation).
        """
        if screen is None:
            return None
        h, w = screen.shape[:2]
        sx, sy = w / 900.0, h / 1600.0
        hsv = cv2.cvtColor(screen, cv2.COLOR_BGR2HSV)
        x0, x1 = int(120 * sx), int(700 * sx)
        bands = [(375, 550), (595, 765), (810, 985), (1030, 1200)]
        scores = []
        for rank, (by0, by1) in enumerate(bands, 1):
            roi = hsv[int(by0 * sy) : int(by1 * sy), x0:x1]
            if roi.size == 0:
                scores.append((0.0, rank))
                continue
            gold = cv2.inRange(roi, (16, 130, 170), (34, 255, 255))
            scores.append((float((gold > 0).mean()), rank))
        best_ratio, best_rank = max(scores, key=lambda x: x[0])
        return best_rank if best_ratio >= 0.22 else None

    @staticmethod
    def _decode_signed_trophy_roi(roi_bgr):
        """Parse signed integer (`+XX` / `-XX`) from a bright-text dark-pill ROI.

        Uses connected-component segmentation on bright white/green/red glyphs
        with sign detection (`+` tall cross vs `-` wide horizontal bar) and
        template matching against `templates/digits/` when available.
        Returns `int | None` clamped to plausible Merge Tactics trophy deltas `[-50, +60]`.
        """
        if roi_bgr is None or roi_bgr.size == 0:
            return None
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        # Bright white or bright green (+) or bright salmon-red (-) glyphs on dark pill
        white = cv2.inRange(hsv, (0, 0, 185), (180, 65, 255))
        green_pos = cv2.inRange(hsv, (38, 80, 130), (88, 255, 255))
        red_neg = cv2.inRange(hsv, (0, 90, 140), (12, 255, 255)) | cv2.inRange(hsv, (168, 90, 140), (180, 255, 255))
        fg = white | green_pos | red_neg
        h_r, w_r = fg.shape[:2]
        if h_r < 12 or w_r < 20:
            return None

        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(fg, 8)
        comps = []
        for i in range(1, n_cc):
            x, y, cw, ch, area = stats[i]
            if area < 10 or cw > int(w_r * 0.45):
                continue
            min_ch = max(2, int(h_r * 0.04)) if (cw >= 8 and cw / max(1.0, float(ch)) >= 1.65) else max(4, int(h_r * 0.10))
            if ch < min_ch or ch > int(h_r * 0.92):
                continue
            comps.append((x, y, cw, ch, area))
        if len(comps) < 2:
            return None
        comps.sort(key=lambda c: c[0])

        # Determine sign from leftmost symbol or dominant sign color
        sign = 0
        sx0, sy0, scw, sch, sarea = comps[0]
        aspect0 = scw / max(1.0, float(sch))
        fill0 = sarea / max(1.0, float(scw * sch))
        next_ch = max(c[3] for c in comps[1:])
        next_cy = comps[1][1] + 0.5 * comps[1][3]
        sign_cy = sy0 + 0.5 * sch
        is_mid_aligned = abs(sign_cy - next_cy) <= max(6.0, 0.25 * next_ch)

        if aspect0 >= 1.65 and sch <= int(h_r * 0.35):
            sign = -1
            digit_comps = comps[1:]
        elif (
            0.90 <= aspect0 <= 2.50
            and sch <= max(10, int(next_ch * 0.38))
            and fill0 >= 0.72
            and is_mid_aligned
        ):
            # Supercell bold font chunky minus (calibrated on real 900x1600 `-8`: 9x8, fill=0.92)
            sign = -1
            digit_comps = comps[1:]
        elif 0.65 <= aspect0 <= 1.45 and sch <= int(h_r * 0.62):
            # Check cross symmetry for '+' (center lines filled AND corners open)
            patch = fg[sy0 : sy0 + sch, sx0 : sx0 + scw]
            mid_r = float((patch[sch // 2, :] > 0).mean()) if sch > 0 else 0.0
            mid_c = float((patch[:, scw // 2] > 0).mean()) if scw > 0 else 0.0
            q_r, q_c = max(1, sch // 4), max(1, scw // 4)
            corners = (
                float((patch[:q_r, :q_c] > 0).mean())
                + float((patch[:q_r, -q_c:] > 0).mean())
                + float((patch[-q_r:, :q_c] > 0).mean())
                + float((patch[-q_r:, -q_c:] > 0).mean())
            ) / 4.0
            if mid_r >= 0.65 and mid_c >= 0.65 and corners <= 0.45:
                sign = +1
                digit_comps = comps[1:]
            else:
                digit_comps = comps
        else:
            digit_comps = comps

        if sign == 0:
            g_cnt = int((green_pos > 0).sum())
            r_cnt = int((red_neg > 0).sum())
            if g_cnt > r_cnt + 25:
                sign = +1
            elif r_cnt > g_cnt + 25:
                sign = -1

        if sign == 0 or not digit_comps:
            return None

        # Decode 1-2 digits via simple 7-segment / zone-density classifier (zero external OCR dep)
        digits = []
        for x, y, cw, ch, _ in digit_comps[:2]:
            if ch < int(h_r * 0.32):
                continue
            glyph = fg[y : y + ch, x : x + cw]
            g16 = cv2.resize(glyph, (12, 20), interpolation=cv2.INTER_NEAREST) > 0
            # Narrow vertical stroke -> '1'
            if cw / max(1.0, float(ch)) < 0.42:
                digits.append("1")
                continue
            # Segment occupancy: top, mid, bot (strict interior columns to separate '0' vs '8'), ul, ur, ll, lr
            top = float(g16[0:4, 3:9].mean()) > 0.30
            mid = float(g16[8:12, 4:8].mean()) > 0.30
            bot = float(g16[16:20, 3:9].mean()) > 0.30
            ul = float(g16[3:10, 0:4].mean()) > 0.30
            ur = float(g16[3:10, 8:12].mean()) > 0.30
            ll = float(g16[10:17, 0:4].mean()) > 0.30
            lr = float(g16[10:17, 8:12].mean()) > 0.30
            segs = (top, mid, bot, ul, ur, ll, lr)
            table = {
                (True, False, True, True, True, True, True): "0",
                (True, True, True, False, True, True, False): "2",
                (True, True, True, False, True, False, True): "3",
                (False, True, False, True, True, False, True): "4",
                (True, True, True, True, False, False, True): "5",
                (True, True, True, True, False, True, True): "6",
                (True, False, False, False, True, False, True): "7",
                (True, True, True, True, True, True, True): "8",
                (True, True, True, True, True, False, True): "9",
            }
            best_d = min(
                table.items(),
                key=lambda kv: sum(a != b for a, b in zip(segs, kv[0])),
            )
            hamming = sum(a != b for a, b in zip(segs, best_d[0]))
            if hamming <= 1:
                digits.append(best_d[1])
            else:
                return None

        if not digits:
            return None
        val = sign * int("".join(digits))
        return val if -50 <= val <= 60 else None

    def results_trophy_delta(self, screen):
        """Read signed post-match trophy delta (`+XX` / `-XX`) on `900x1600` results screens.

        Calibrated on real Spanish-UI `900x1600` post-match splash screens
        (Page 1 laurel wreath + dark pill `[gold star] -8` at `x=350..560, y=635..715`,
        followed by Page 2 scoreboard). Slices strictly right of the gold star badge
        when present so the icon never interferes with sign/digit OCR.
        """
        if screen is None or getattr(screen, "ndim", 0) != 3:
            return None
        h, w = screen.shape[:2]
        if h < 160 or w < 90:
            return None
        sx, sy = w / 900.0, h / 1600.0

        # 1. If on scoreboard results page (Page 2), check right-hand trophy column of our gold row
        place = self.results_placement(screen)
        if place is not None:
            bands = [(375, 550), (595, 765), (810, 985), (1030, 1200)]
            by0, by1 = bands[place - 1]
            row_trophy_roi = screen[int((by0 + 25) * sy) : int((by1 - 25) * sy), int(680 * sx) : int(860 * sx)]
            parsed = self._decode_signed_trophy_roi(row_trophy_roi)
            if parsed is not None:
                return parsed

        # 2. Laurel splash page trophy pill (Page 1, dark rounded pill beneath laurel wreath)
        pill_roi = screen[int(635 * sy) : int(718 * sy), int(350 * sx) : int(565 * sx)]
        if pill_roi.size > 0:
            dark_frac = float((pill_roi.max(axis=2) <= 72).mean())
            if dark_frac >= 0.20:
                hsv_p = cv2.cvtColor(pill_roi, cv2.COLOR_BGR2HSV)
                gold_star = cv2.inRange(hsv_p, (14, 100, 145), (36, 255, 255))
                gs_left = gold_star[:, : int(pill_roi.shape[1] * 0.55)]
                _, xs = np.where(gs_left > 0)
                if len(xs) >= int(120 * sx * sy):
                    text_x0 = min(pill_roi.shape[1] - int(24 * sx), int(xs.max()) + int(4 * sx))
                    parsed = self._decode_signed_trophy_roi(pill_roi[:, text_x0:])
                    if parsed is not None:
                        return parsed
                return self._decode_signed_trophy_roi(pill_roi)
        return None

    def results_summary(self, screen):
        """Return `{'place': 1..4|None, 'trophy_delta': int|None}` for post-match telemetry."""
        return {
            "place": self.results_placement(screen),
            "trophy_delta": self.results_trophy_delta(screen),
        }

    @staticmethod
    def _normalize_ruler_name(name):
        """Normalize skin variants from `templates/rulers/*.png` to canonical ruler IDs."""
        if not name:
            return None
        low = str(name).strip().lower()
        for prefix, canon in (
            ("dagger_duchess", "dagger_duchess"),
            ("spirit_empress", "empress"),
            ("empress", "empress"),
            ("elixir_loong", "elixir_loong"),
            ("loong", "elixir_loong"),
            ("royale_king", "royale_king"),
            ("barbarian_king", "barbarian_king"),
            ("goblin_queen", "goblin_queen"),
            ("battle_machine", "battle_machine"),
        ):
            if low.startswith(prefix):
                return canon
        return low

    def _identify_ruler_slot(self, screen, slot):
        """Identify the ruler portrait in top-bar `slot` (0..3) using inner portrait crop + fallback."""
        if screen is None or self._ruler_sift is None:
            return None
        h, w = screen.shape[:2]
        cw = w // 4
        if cw < 40:
            return None
        bh_inner = max(10, int(h * 0.085))
        x0_in = slot * cw + int(cw * 0.12)
        x1_in = (slot + 1) * cw - int(cw * 0.12)
        inner = screen[int(bh_inner * 0.03) : int(bh_inner * 0.94), x0_in:x1_in]
        if inner.size > 0:
            name, _ = self._ruler_sift.identify(inner, min_inliers=11, min_corr=0.40)
            if name:
                return self._normalize_ruler_name(name)
        band_h = max(10, int(h * 0.10))
        crop = screen[0:band_h, slot * cw : (slot + 1) * cw]
        if crop.size == 0:
            return None
        name, _ = self._ruler_sift.identify(crop, min_inliers=11, min_corr=0.40)
        return self._normalize_ruler_name(name)

    def next_opponent_ruler(self, screen):
        """Identify our next opponent's ruler from the glowing pink top-bar portrait.

        Returns e.g. 'dagger_duchess' (matched against `templates/rulers/*.png`)
        or None if unknown / no matchup strip visible.
        """
        if screen is None or self._ruler_sift is None:
            return None
        matchup = self.top_bar_matchup(screen)
        if not matchup:
            return None
        return self._identify_ruler_slot(screen, matchup["opp_slot"])

    def alive_opponent_rulers(self, screen):
        """Identify all living opponents' rulers from the top player bar (0 taps).

        Scans every non-self, non-dead slot against `templates/rulers/*.png`
        and returns a tuple of canonical ruler IDs (e.g. `('empress', 'elixir_loong')`).
        """
        if screen is None or self._ruler_sift is None:
            return ()
        matchup = self.top_bar_matchup(screen)
        if not matchup:
            return ()
        self_slot = matchup["self_slot"]
        dead_slots = set(matchup.get("dead_slots") or ())
        rulers = []
        for slot in range(4):
            if slot == self_slot or slot in dead_slots:
                continue
            canon = self._identify_ruler_slot(screen, slot)
            if canon:
                rulers.append(canon)
        return tuple(rulers)

    def has_modifier_banner(self, screen):
        """True when the bright blue R1 match modifier card is visible in the arena center."""
        if screen is None:
            return False
        h, w = screen.shape[:2]
        sx, sy = w / 900.0, h / 1600.0
        x0, y0, x1, y1 = MODIFIER_BANNER_RECT
        roi = screen[int(y0 * sy) : int(y1 * sy), int(x0 * sx) : int(x1 * sx)]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, (100, 140, 140), (118, 255, 255))
        return float((blue > 0).mean()) >= 0.45

    def detect_modifier_info(self, screen):
        """Return `(modifier_id, method, score)` or `(None, None, 0.0)`.

        Uses fast template matching (`TM_CCOEFF_NORMED >= 0.82`) on border-free
        inner emblems first (< 2 ms; cross-modifier correlation <= 0.46), with a
        strict scale-invariant SIFT fallback (`min_inliers=18, min_corr=0.52`)
        only when a bright cyan emblem is visible (handles pop-in scaling).
        """
        if screen is None or not self._modifier_icons:
            return None, None, 0.0
        h, w = screen.shape[:2]
        sx, sy = w / 900.0, h / 1600.0
        x0, y0, x1, y1 = MODIFIER_SEARCH_RECT
        roi = screen[int(y0 * sy) : int(y1 * sy), int(x0 * sx) : int(x1 * sx)]
        if roi.size == 0:
            return None, None, 0.0
        if (w, h) != (900, 1600):
            roi = cv2.resize(roi, (x1 - x0, y1 - y0))

        best_name, best_score = None, 0.0
        for name, tpl in self._modifier_icons.items():
            if roi.shape[0] < tpl.shape[0] or roi.shape[1] < tpl.shape[1]:
                continue
            res = cv2.matchTemplate(roi, tpl, cv2.TM_CCOEFF_NORMED)
            _, score, _, _ = cv2.minMaxLoc(res)
            if score > best_score:
                best_name, best_score = name, float(score)
        if best_score >= MODIFIER_TM_THRESHOLD:
            return best_name, "TM", best_score

        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        cyan_ratio = float((cv2.inRange(hsv, (85, 80, 160), (115, 255, 255)) > 0).mean())
        if cyan_ratio >= 0.08 and self._modifier_sift is not None:
            sift_name, inliers = self._modifier_sift.identify(
                roi, min_inliers=18, min_corr=0.52
            )
            if sift_name is not None:
                return sift_name, "SIFT", float(inliers)
        return None, None, best_score

    def detect_modifier(self, screen):
        """Identify the active R1 match modifier from its central hexagonal emblem."""
        mod_id, _, _ = self.detect_modifier_info(screen)
        return mod_id

    def is_hex_empty(self, screen, row, col, grass_threshold=0.82):
        """True if playable arena hex `(row, col)` is uncovered green grass.

        Calibrated on live 7/7 board frames: empty hexes measure 87-100% uniform
        green grass, whereas any hex holding a troop (even if its blue health
        bar is temporarily occluded by a merge/+1 popup!) measures 20-72%.
        """
        if screen is None:
            return False
        if not (0 <= row < len(PLAYER_HEX_ROWS) and 0 <= col < len(PLAYER_HEX_ROWS[row])):
            return False
        h, w = screen.shape[:2]
        sx, sy = w / 900.0, h / 1600.0
        hx, hy = PLAYER_HEX_ROWS[row][col]
        x0 = max(0, int((hx - 32) * sx))
        x1 = min(w, int((hx + 32) * sx))
        y0 = max(0, int((hy - 38) * sy))
        y1 = min(h, int((hy + 22) * sy))
        roi = screen[y0:y1, x0:x1]
        if roi.size == 0:
            return False
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        grass = cv2.inRange(hsv, (28, 70, 95), (52, 225, 225))
        return float((grass > 0).mean()) >= grass_threshold
