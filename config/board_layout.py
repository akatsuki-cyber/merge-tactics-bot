"""
Screen regions of the live Merge Tactics match, measured on a 900x1600 capture.

Everything here is in screenshot pixels (the bot always captures 900x1600).
The rectangles were measured on a Season 11 match; if the UI is restyled, the
quickest way to re-measure is to take a screenshot, open it and read the boxes.
"""

BASE_WIDTH = 900
BASE_HEIGHT = 1600


def to_normalized_point(x, y, base_w=BASE_WIDTH, base_h=BASE_HEIGHT):
    """Convert pixel coordinates `(x, y)` into resolution-independent `[0, 1]` ratios."""
    return float(x) / float(base_w), float(y) / float(base_h)


def scale_point(x, y, width=BASE_WIDTH, height=BASE_HEIGHT, base_w=BASE_WIDTH, base_h=BASE_HEIGHT):
    """Scale a calibrated `(x, y)` point to `(width, height)` (exact identity at 900x1600)."""
    if width == base_w and height == base_h:
        return int(x), int(y)
    return int(round(x * width / float(base_w))), int(round(y * height / float(base_h)))


def scale_rect(rect, width=BASE_WIDTH, height=BASE_HEIGHT, base_w=BASE_WIDTH, base_h=BASE_HEIGHT):
    """Scale a `(x0, y0, x1, y1)` rectangle to `(width, height)`."""
    x0, y0, x1, y1 = rect
    sx0, sy0 = scale_point(x0, y0, width, height, base_w, base_h)
    sx1, sy1 = scale_point(x1, y1, width, height, base_w, base_h)
    return (sx0, sy0, sx1, sy1)

# Three shop cards of the deploy phase: (y0, y1, x0, x1). Measured on Season 12
# frames: the card art sits a little lower and wider than in Season 11, and this
# crop gives the card identifier about 25% more matching points.
SHOP_TILES = [
    (1390, 1555, 210, 350),
    (1390, 1555, 350, 490),
    (1390, 1555, 505, 645),
]

# Tap target of each shop card (its centre)
SHOP_CENTERS = [(255, 1460), (405, 1460), (555, 1460)]

# Golden elixir cost badge in the top-left corner of every shop card. The crop
# stops above the bottom of the badge so the card art underneath (which is just
# as bright as the digit) does not leak extra glyphs into the reading.
COST_BADGES = [
    (1378, 1420, 192, 238),
    (1378, 1420, 342, 388),
    (1378, 1420, 492, 538),
]

# Neon-green upward merge arrow in the top-right corner of any shop card that
# merges with a troop currently on the board or bench (including starter,
# quest-reward, and Pandora bench troops). Calibrated at 900x1600.
MERGE_ARROW_BADGES = [
    (1365, 1435, 305, 365),
    (1365, 1435, 455, 515),
    (1365, 1435, 605, 665),
]
MERGE_ARROW_HSV_LOW = (42, 130, 185)
MERGE_ARROW_HSV_HIGH = (62, 255, 255)
MERGE_ARROW_MIN_PIXELS = 180

# Elixir drop badge (bottom right)
ELIXIR_RECT = (660, 1455, 820, 1580)

# Hex arena where troops are deployed, and the bench strip underneath it
ARENA_RECT = (230, 575, 745, 1240)
# Calibrated orb box: includes left arena margin (x=145..230 where orbs drop)
# while excluding opponent bench (y<610), Ruler Quest icon (x>725), and our bench (y>1225).
ORB_ARENA_RECT = (145, 610, 725, 1225)
BENCH_RECT = (168, 1248, 630, 1345)

# Elixir orbs: bright glowing spheres on the arena (real orbs read V~255, while
# light grass hexes read H=34..40, S=155..175, V=182..209). Keeping H outside
# 33..41 and V>=212 on warm/green hues eliminates grass false positives while
# catching gold, green, cyan/blue, magenta and rose orbs cleanly.
ORB_RANGES = [
    {"low": (14, 40, 212), "high": (32, 255, 255)},    # gold / amber (incl. saturated gold orbs!)
    {"low": (42, 45, 212), "high": (72, 195, 255)},    # green
    {"low": (73, 45, 195), "high": (119, 215, 255)},   # cyan / blue
    {"low": (120, 45, 190), "high": (174, 215, 255)},  # magenta / violet
    {"low": (175, 55, 212), "high": (180, 210, 255)},  # rose (high hue)
    {"low": (0, 55, 212), "high": (13, 210, 255)},     # rose / orange (low hue)
]
# A live orb is a pale disk ~60-90px across, but pulsing or partially occluded
# orbs can appear smaller or slightly elongated.
ORB_MIN_DIAMETER = 40
ORB_MAX_DIAMETER = 165
ORB_MIN_FILL = 0.45
ORB_MIN_ASPECT = 0.72
ORB_MAX_ASPECT = 1.38
# Cooldown avoids re-tapping orbs already flying into the elixir bar
ORB_TAP_COOLDOWN = 1.6
ORB_DEDUP_RADIUS = 48
ORB_FLIGHT_CORRIDOR_PX = 55
ORB_FLIGHT_COOLDOWN = 0.90

# "Fase de despliegue" / "Fase de batalla" label (top left)
PHASE_LABEL_RECT = (0, 190, 300, 260)
PHASE_LABELS = {
    "deploy": "templates/phases/deploy_label.png",
    "battle": "templates/phases/battle_label.png",
}
PHASE_THRESHOLD = 0.9

# End-of-match buttons (templates/buttons), matched anywhere on screen to walk
# out of results and start the next match. None of them appear during play.
# "abandon" comes before "view": the elimination banner shows both, and leaving
# the match is faster than spectating the survivors first.
END_BUTTONS = {
    "rematch": "templates/buttons/rematch.png",  # "Jugar de Nuevo" on the results board
    "abandon": "templates/buttons/abandon.png",  # "Abandonar" on the elimination banner
    "view": "templates/buttons/view.png",        # "Ver" on the elimination banner
    "leave": "templates/buttons/leave.png",      # "Salir" while spectating survivors
}
END_BUTTON_THRESHOLD = 0.9

# Network disconnect modal ("Conexión perdida" -> "Reintentar" button)
RETRY_CONNECTION_BUTTON = "templates/buttons/retry_connection.png"
RETRY_CONNECTION_RECT = (100, 800, 380, 960)
RETRY_CONNECTION_THRESHOLD = 0.85

# Lobby "Batalla" (search match) button word, matched to start a match
SEARCH_BUTTON = "templates/buttons/search.png"
SEARCH_THRESHOLD = 0.9

# Bottom bench slots (5 wooden planks, x dividers at 168/261/353/446/538/630,
# y=1248..1345 on a 900x1600 capture).
BENCH_CELLS = [(214, 1295), (307, 1295), (399, 1295), (492, 1295), (584, 1295)]
BENCH_SLOT_RECTS = [
    (175, 1255, 255, 1335),
    (268, 1255, 348, 1335),
    (360, 1255, 440, 1335),
    (453, 1255, 533, 1335),
    (545, 1255, 625, 1335),
]
# Empty wooden bench planks measure 0.89-0.96 uniform wood ratio; 0.84 catches
# small ranged units (firecracker, spear_goblin) while keeping 0 false positives.
BENCH_EMPTY_WOOD_THRESHOLD = 0.84

# Player's 4 playable hex rows (5 hexes per row, staggered alternating rows),
# calibrated on a 900x1600 Season 12 capture: row 0 = frontline, row 3 = backline.
PLAYER_HEX_ROWS = [
    [(272, 958), (368, 958), (464, 958), (560, 958), (656, 958)],  # row 0 (front)
    [(224, 1034), (321, 1034), (418, 1034), (515, 1034), (612, 1034)],  # row 1 (mid-front)
    [(274, 1112), (372, 1112), (470, 1112), (568, 1112), (666, 1112)],  # row 2 (mid-back)
    [(222, 1188), (321, 1188), (420, 1188), (519, 1188), (618, 1188)],  # row 3 (back)
]

# Regions where friendly cyan-blue unit health bars appear during deploy phase
PLAYER_BOARD_BAR_RECT = (155, 815, 740, 1165)
PLAYER_BENCH_BAR_RECT = (145, 1165, 665, 1285)
# Vertical offset (px at 900x1600) from a unit's health bar to its hex/body centre.
# Empirically calibrated across 8 live Season 12 bars: row 0 (y=958) bars sit at
# y=830..842 (dy=116..128), row 2 (y=1112) at y=986 (dy=126), row 3 (y=1188) at
# y=1036..1052 (dy=136..152). Using 128px eliminates the row-3 -> hex(2,0)/(2,4) snap bug!
HEALTH_BAR_TO_BODY_DY = 128
# Star badge HSV thresholds (measured on 1* bronze, 2* silver, 3* gold, 4* pearl-platinum badges)
STAR_GOLD_LOW = (18, 130, 190)
STAR_GOLD_HIGH = (34, 255, 255)
STAR_BRONZE_LOW_1 = (0, 100, 130)
STAR_BRONZE_HIGH_1 = (17, 255, 255)
STAR_BRONZE_LOW_2 = (172, 100, 130)
STAR_BRONZE_HIGH_2 = (180, 255, 255)
STAR_SILVER_LOW = (0, 0, 165)
STAR_SILVER_HIGH = (180, 65, 255)
# 4* prismatic/pearl-ivory badge (calibrated on live Season 12 Goblin 4*: 46-50px vs 0px on 2*)
STAR_PEARL_LOW_1 = (0, 22, 190)
STAR_PEARL_HIGH_1 = (32, 95, 255)
STAR_PEARL_LOW_2 = (145, 18, 190)
STAR_PEARL_HIGH_2 = (180, 95, 255)
STAR_COOL_SILVER_LOW = (70, 8, 165)
STAR_COOL_SILVER_HIGH = (135, 70, 255)

# Drag target on the shop bar used to sell a troop by dragging it downwards
SELL_DROP_POINT = (450, 1460)

# Card portrait inside the unit panel that opens when tapping a troop. The panel
# only appears for an occupied slot, so it doubles as the occupancy test.
UNIT_PANEL_RECT = (425, 200, 575, 330)
UNIT_PANEL_MIN_INLIERS = 15
UNIT_PANEL_MIN_CORR = 0.5
# Tapping outside the unit panel closes it (the panel has no close button).
PANEL_CLOSE_TAP = (60, 760)

# Sell button that appears after selecting a unit. This is the localised button
# ("Vender" in Spanish); re-capture it if the game language changes.
SELL_BUTTON = "templates/sell.png"
SELL_THRESHOLD = 0.85

# Ruler Quest reward (Season 12 replaced the quest orbs). The milestone icon
# sits above the Ruler, right of the arena. The template was cut from the icon
# while a reward was ready, so a match means a reward is waiting to be claimed.
REWARD_TEMPLATE_DIR = "templates/rewards"
# Icons of rewards the bot cannot name yet are kept here, so they can be named
# later by copying the file into templates/rewards/ under its reward id.
UNKNOWN_REWARD_DIR = "debug_images/rewards"
QUEST_ICON_RECT = (715, 970, 835, 1090)
QUEST_ICON_CORE_RECT = (730, 985, 818, 1078)
QUEST_ICON_CENTER = (774, 1030)
QUEST_ICON_THRESHOLD = 0.85
# Digit-independent golden sunburst detection for ready quest rewards:
# Ready (3/6, 4/6, 6/9, 9/9) reads gold_ratio >= 0.22; unready/claimed reads <= 0.055.
QUEST_GOLD_LOW = (16, 140, 200)
QUEST_GOLD_HIGH = (34, 255, 255)
QUEST_BLUE_LOW = (92, 110, 150)
QUEST_BLUE_HIGH = (118, 255, 255)
QUEST_GOLD_MIN_RATIO = 0.14

# Panel that opens on the icon: two reward rows on a blue plate, red X in the
# top-right corner. The rows are stacked, so option 0 is the top one.
REWARD_PANEL_CLOSE_RECT = (700, 480, 810, 600)
REWARD_PANEL_THRESHOLD = 0.9
REWARD_OPTION_CENTERS = [(450, 660), (450, 865)]
# Icon box of each row, a little bigger than the reward templates so the match
# can slide by a few pixels.
REWARD_ICON_RECTS = [(185, 560, 365, 770), (190, 760, 370, 970)]
REWARD_ICON_THRESHOLD = 0.75

# Round 1 match modifier banner (language-independent hexagonal emblem centered
# at the top of the blue modifier card, calibrated on 10 live 900x1600 captures).
MODIFIER_TEMPLATE_DIR = "templates/modifiers"
MODIFIER_SEARCH_RECT = (320, 410, 580, 680)
MODIFIER_BANNER_RECT = (220, 580, 680, 820)
MODIFIER_TM_THRESHOLD = 0.82

# Floating item tray slot (T1/T3 Equipment & T2 Trait Emblems) anchored above
# shop card 1 / bottom-left bench border. Calibrated from live Season 12 tablet
# capture: dragging from ITEM_TRAY_CENTER onto a board troop equips the item
# (tray core mean absolute diff ~57 when equipped vs ~1-3 when unchanged).
ITEM_TRAY_RECT = (212, 1300, 294, 1380)
ITEM_TRAY_CENTER = (252, 1340)
ITEM_TRAY_RETRY_CENTER = (258, 1348)
ITEM_EQUIP_DIFF_MIN = 16.0
