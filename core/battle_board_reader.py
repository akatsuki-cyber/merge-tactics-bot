"""
Enemy half-board reader at `battle_start` for Android 900x1600 (Spanish UI).

Inspired by `arapchonok/CR-Merge-Tactics-AI-Bot` (`mt_battle_board.py`), rebuilt
natively for our `900x1600` arena geometry (`BoardReader.enemy_units_detected`)
with zero copied coordinates or visual assets:

1. **White shield bar bridging**: Tank 2/4/6 & Maiden's Shield insert a bright
   white segment across the red enemy HP bar (`[red][white]`). Standard red-only
   connected-component checks fragment or drop these bars; we detect white shield
   strips inline with red segments and bridge them into a single unit with
   `has_shield=True`.
2. **Combat-start banner glare handling**: The yellow-green `"¡Empieza!"` /
   `"Start!"` banner can overlap row-0 enemy HP bars and cast glare onto adjacent
   star badges. We detect banner-glare pixels in the bar vicinity so row-0 units
   are preserved cleanly and tagged with `banner_glare=True`.
3. **1*-4* star classification + optional ONNX crop ID**: Reuses
   `BoardReader._classify_star(..., is_enemy=True)` and optional zero-tap
   `perception` classifier, feeding `FlightRecorder.log_battle_start_enemy()`
   to automatically enrich `data/reference/field_s12.json`.

Note: Upper-half arena box `[155..745, 555..905]` matches our existing calibrated
`BoardReader.enemy_units_detected` bounds on `900x1600`; fine-tuning row-0 banner
exclusion thresholds should be verified on native `900x1600` `battle_start` captures
once collected on tablet.
"""

from __future__ import annotations

from dataclasses import dataclass
import cv2
import numpy as np

from config.board_layout import HEALTH_BAR_TO_BODY_DY
from core.board_state import BoardReader


@dataclass
class BattleEnemyUnit:
    row: int
    col: int
    star: int
    x: int
    y: int
    bar_x: int
    bar_y: int
    bar_w: int
    has_shield: bool = False
    banner_glare: bool = False
    name: str | None = None
    confidence: float = 0.0

    def to_dict(self) -> dict:
        return {
            "row": int(self.row),
            "col": int(self.col),
            "star": int(self.star),
            "x": int(self.x),
            "y": int(self.y),
            "has_shield": bool(self.has_shield),
            "banner_glare": bool(self.banner_glare),
            "name": str(self.name) if self.name is not None else None,
            "confidence": round(float(self.confidence), 3),
        }


def read_battle_start_enemy_board(
    screen: np.ndarray,
    perception=None,
    min_crop_conf: float = 0.65,
) -> list[BattleEnemyUnit]:
    """Read enemy units on the upper half-board (rows 0..3, cols 0..4) at `battle_start`."""
    if screen is None or getattr(screen, "ndim", 0) != 3:
        return []
    h, w = screen.shape[:2]
    if h < 160 or w < 90:
        return []
    sx, sy = w / 900.0, h / 1600.0

    # Upper enemy playable grass arena on 900x1600 (rows 3..0 from top to river at y=890,
    # extending slightly to y=1020 to catch frontline units/assassins at battle_start)
    x0, y0 = int(155 * sx), int(555 * sy)
    x1, y1 = int(745 * sx), int(1020 * sy)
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

    # 1. Red enemy HP bar mask
    red1 = cv2.inRange(hsv_roi, (0, 140, 145), (9, 255, 255))
    red2 = cv2.inRange(hsv_roi, (169, 140, 145), (180, 255, 255))
    red_mask = red1 | red2

    # 2. White shield bar mask (bright low-saturation horizontal strips)
    white_mask = cv2.inRange(hsv_roi, (0, 0, 210), (180, 55, 255))

    # 3. Combat-start banner mask ("¡Ya empieza!" white bold text with black outline in
    #    center band y=745..855, x=275..625, plus optional neon-yellow glare S>=180 H=22..36
    #    strictly excluding green arena grass H=38..68!)
    dark_outline = cv2.inRange(hsv_roi, (0, 0, 0), (180, 255, 62))
    kernel9 = np.ones((9, 9), np.uint8)
    white_near_black = white_mask & cv2.dilate(dark_outline, kernel9, iterations=1)
    neon_yellow = cv2.inRange(hsv_roi, (22, 180, 195), (36, 255, 255))
    banner_mask = white_near_black | neon_yellow
    # Restrict white-text banner detection strictly to the center "¡Ya empieza!" band
    by_lo = max(0, int(745 * sy) - y0)
    by_hi = min(hsv_roi.shape[0], int(855 * sy) - y0)
    bx_lo = max(0, int(275 * sx) - x0)
    bx_hi = min(hsv_roi.shape[1], int(625 * sx) - x0)
    banner_band = np.zeros_like(banner_mask)
    if by_hi > by_lo and bx_hi > bx_lo:
        banner_band[by_lo:by_hi, bx_lo:bx_hi] = banner_mask[by_lo:by_hi, bx_lo:bx_hi]
    banner_mask = banner_band | neon_yellow

    # Collect horizontal red bar fragments (calibrated on 900x1600 live frames:
    # full enemy bar is 62-68px wide, height 7-21px when level badge touches bottom-right)
    min_frag_w = max(8, int(12 * sx))
    max_bar_w = int(76 * sx)
    min_h = max(3, int(4 * sy))
    max_h = int(23 * sy)

    cnt, _, stats, _ = cv2.connectedComponentsWithStats(red_mask, 8)
    frags = []
    for i in range(1, cnt):
        rx, ry, rw, rh, area = stats[i]
        if rw < min_frag_w or rw > max_bar_w or rh < min_h or rh > max_h:
            continue
        if area < max(24, int(36 * sx * sy)):
            continue
        if rw / max(1, rh) < 1.1:
            continue
        frags.append([rx, ry, rx + rw, ry + rh, rh, False])

    if not frags:
        return []

    # Sort left-to-right, top-to-bottom and bridge split red+white shield fragments of the SAME unit
    # (span capped at 76px so adjacent units separated by ~26px never merge into one!)
    frags.sort(key=lambda f: (f[1], f[0]))
    merged = []
    max_dy = max(4, int(6 * sy))
    max_gap = max(10, int(26 * sx))
    for f in frags:
        rx0, ry0, rx1, ry1, rh, has_sh = f
        bridged = False
        for m in merged:
            mx0, my0, mx1, my1, mrh, m_sh = m
            if abs(ry0 - my0) <= max_dy and 0 <= rx0 - mx1 <= max_gap and (rx1 - mx0) <= max_bar_w:
                gx0, gx1 = max(0, mx1 - 1), min(hsv_roi.shape[1], rx0 + 1)
                gy0, gy1 = max(0, min(my0, ry0)), min(hsv_roi.shape[0], max(my1, ry1))
                gap_white = white_mask[gy0:gy1, gx0:gx1]
                gap_banner = banner_mask[gy0:gy1, gx0:gx1]
                w_ratio = float((gap_white > 0).mean()) if gap_white.size else 0.0
                b_ratio = float((gap_banner > 0).mean()) if gap_banner.size else 0.0
                if w_ratio >= 0.20 or b_ratio >= 0.22:
                    m[2] = max(mx1, rx1)
                    m[1] = min(my0, ry0)
                    m[3] = max(my1, ry1)
                    m[4] = max(mrh, rh)
                    m[5] = m_sh or (w_ratio >= 0.20)
                    bridged = True
                    break
        if not bridged:
            merged.append(f)

    # Also detect trailing right-side white shield bar attached to a single red segment
    min_full_w = int(30 * sx)
    min_banner_w = int(22 * sx)
    center_y = 890.0 * sy
    grass_x0, grass_w = 155.0 * sx, 590.0 * sx
    dedup_r2 = (42.0 * sx) ** 2

    units: list[BattleEnemyUnit] = []
    for mx0, my0, mx1, my1, mrh, has_sh in merged:
        bw_red = mx1 - mx0
        # Probe immediately right of the red bar (when shorter than full ~65px bar) for white shield
        if bw_red < int(60 * sx):
            probe_x1 = min(hsv_roi.shape[1], mx0 + max_bar_w, mx1 + int(34 * sx))
            if probe_x1 > mx1 + 4:
                # Sample vertical core of the bar (avoids bright grass/star bleed above/below)
                bar_y1 = min(my1, my0 + int(12 * sy))
                right_strip = white_mask[my0:bar_y1, mx1:probe_x1]
                if right_strip.size and float((right_strip > 0).mean()) >= 0.28:
                    has_sh = True
                    cols_w = np.where(right_strip.any(axis=0))[0]
                    if len(cols_w) > 0:
                        mx1 = mx1 + int(cols_w[-1]) + 1

        # Check banner glare around bar ("¡Ya empieza!" or neon-yellow flash)
        bx0_g = max(0, mx0 - int(10 * sx))
        bx1_g = min(hsv_roi.shape[1], mx1 + int(22 * sx))
        by0_g = max(0, my0 - int(10 * sy))
        by1_g = min(hsv_roi.shape[0], my1 + int(20 * sy))
        glare_roi = banner_mask[by0_g:by1_g, bx0_g:bx1_g]
        banner_glare = bool(glare_roi.size and float((glare_roi > 0).mean()) >= 0.03)

        bw = mx1 - mx0
        eff_min_w = min_banner_w if banner_glare else (int(26 * sx) if has_sh else min_full_w)
        if bw < eff_min_w or bw > max_bar_w + int(12 * sx):
            continue

        gx, gy = x0 + mx0, y0 + my0
        cx = gx + bw // 2
        cy = gy + int(HEALTH_BAR_TO_BODY_DY * sy)
        star = BoardReader._classify_star(
            hsv_pad, gx - px0, gy - py0, min(mrh, int(14 * sy)), is_enemy=True, scale=sx
        )
        col = max(0, min(4, int((cx - grass_x0) / (grass_w / 5.0))))
        dist_from_mid = abs(center_y - cy)
        row = (
            0 if dist_from_mid <= 106 * sy
            else (1 if dist_from_mid <= 183 * sy else (2 if dist_from_mid <= 260 * sy else 3))
        )

        unit_name = None
        unit_conf = 0.0
        if perception is not None and hasattr(perception, "classify_unit_crop"):
            try:
                pred_name, pred_conf = perception.classify_unit_crop(screen, cx, cy)
                if pred_name and float(pred_conf) >= min_crop_conf:
                    unit_name = str(pred_name)
                    unit_conf = float(pred_conf)
            except Exception:
                pass

        cand = BattleEnemyUnit(
            row=row,
            col=col,
            star=star,
            x=cx,
            y=cy,
            bar_x=gx,
            bar_y=gy,
            bar_w=bw,
            has_shield=has_sh,
            banner_glare=banner_glare,
            name=unit_name,
            confidence=unit_conf,
        )
        dup_idx = next(
            (
                idx for idx, ex in enumerate(units)
                if (ex.x - cx) ** 2 + (ex.y - cy) ** 2 < dedup_r2
            ),
            None,
        )
        if dup_idx is not None:
            if cand.star > units[dup_idx].star or cand.bar_w > units[dup_idx].bar_w:
                units[dup_idx] = cand
        else:
            units.append(cand)

    units.sort(key=lambda u: (u.row, u.col))
    return units
