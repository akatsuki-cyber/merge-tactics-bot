"""
Spatial 2D Set-Transformer Combat Surrogate (Stockfish P3 — ONNX CPU Runtime).

Replaces the geometry-blind 207-dim MLP (`combat_surrogate.npz`) with a true
2D-aware Cross-Attention Set-Transformer operating on exact per-unit tokens:
  - Unit identity (`29` Season 12 troops + `trait_dummy` + `unknown`)
  - Exact star tier (`1*..4*`)
  - Exact 2D hex coordinates `(row, col)` + tactical geometry flags
  - Exact 12 Season 12 equipment items BOUND to each specific bearer unit
  - Global context (5 rulers per side, `rounds_lost`, `undead_kos`, combat
    modifiers `bebida_monstruosa`/`ultimo_esfuerzo`, active trait summaries)

Outputs (batched ONNX CPU in `< 2 ms`):
  1. `win_prob`: calibrated $P(\text{A wins})$
  2. `dmg_probs`: full 15-bin signed HP-damage distribution `d in [-7..+7]`
     (`+k`: Team B takes `k` HP damage, `-k`: Team A takes `k` HP damage)
  3. `expected_dmg_to_a`, `expected_dmg_to_b`: exact expected HP loss
  4. `goblin_elixir`: expected combat Goblin elixir generated `(gob_a, gob_b)`
"""

import logging
import os

import numpy as np

from config.modifiers import normalize_modifier_id
from config.traits import TROOP_TRAITS, trait_counts
from config.unit_costs import unit_costs
from config.unit_roles import troop_role
from sim.combat_2d import EQUIPMENT_ALIASES, default_layout_for_team

logger = logging.getLogger(__name__)

DEFAULT_SPATIAL_MODEL = os.path.join("models", "spatial_surrogate.onnx")

MAX_UNITS = 8  # up to 7 troops + 1 Trait Dummy
CANONICAL_TROOPS = tuple(sorted(unit_costs.keys()))
TROOP_TO_IDX = {name: i for i, name in enumerate(CANONICAL_TROOPS)}
DUMMY_IDX = len(CANONICAL_TROOPS)  # 29
UNKNOWN_IDX = DUMMY_IDX + 1        # 30
NUM_TROOP_SLOTS = UNKNOWN_IDX + 1  # 31

EQUIPMENT_ORDER = (
    "pekka_sword",
    "maidens_shield",
    "princes_lance",
    "fishermans_hook",
    "valkyries_axe",
    "lumberjacks_jar",
    "battle_healers_blessing",
    "archer_queens_cape",
    "legendary_shield",
    "legendary_lance",
    "legendary_axe",
    "duchess_dagger",
)
EQ_TO_IDX = {eq: i for i, eq in enumerate(EQUIPMENT_ORDER)}

RULER_ORDER = (
    "royale_king",
    "barbarian_king",
    "spirit_empress",
    "elixir_loong",
    "goblin_queen",
)
RULER_TO_IDX = {r: i for i, r in enumerate(RULER_ORDER)}
RULER_TO_IDX["empress"] = RULER_TO_IDX["spirit_empress"]

MOD_ORDER = (
    "none",
    "bebida_monstruosa",
    "ultimo_esfuerzo",
    "cursed_tile",
    "invisibility_tile",
    "trait_dummy",
    "tile_training",
)
_LEGACY_GLOBAL_DIM = 24

# 31 troop + 3 star + 4 pos + 12 bound items + 2 role = 52 features/unit
UNIT_FEAT_DIM = NUM_TROOP_SLOTS + 3 + 4 + len(EQUIPMENT_ORDER) + 2  # 52
GLOBAL_FEAT_DIM = 5 + 5 + 2 + 2 + (len(MOD_ORDER) + 1) + 6  # 28
DMG_BINS = tuple(range(-7, 8))  # 15 bins: -7..-1 (A loses HP), 0 (draw), +1..+7 (B loses HP)
NUM_DMG_BINS = len(DMG_BINS)


def _normalize_team_items(units_list, raw_items):
    """Map equipment items to specific unit indices `0..len(units_list)-1`."""
    bound = {i: [] for i in range(len(units_list))}
    if not raw_items or not units_list:
        return bound
    real_idxs = [i for i, u in enumerate(units_list) if u["name"] != "trait_dummy"]
    if not real_idxs:
        return bound
    fallback_i = 0
    for entry in raw_items:
        if isinstance(entry, dict):
            eq = entry.get("item") or entry.get("id")
            b_idx = entry.get("unit_idx")
            b_name = entry.get("bearer")
        elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
            eq, second = entry[0], entry[1]
            b_idx = second if isinstance(second, int) else None
            b_name = second if isinstance(second, str) else None
        else:
            eq, b_idx, b_name = str(entry), None, None
        eq_norm = EQUIPMENT_ALIASES.get(str(eq), str(eq))
        if eq_norm not in EQ_TO_IDX:
            continue
        target = None
        if b_idx is not None and 0 <= b_idx < len(units_list) and units_list[b_idx]["name"] != "trait_dummy":
            target = b_idx
        elif b_name:
            matches = [i for i in real_idxs if units_list[i]["name"] == b_name]
            if matches:
                target = max(matches, key=lambda i: units_list[i]["star"])
        if target is None:
            target = real_idxs[fallback_i % len(real_idxs)]
            fallback_i += 1
        bound[target].append(eq_norm)
    return bound


def _encode_side_tokens(team_spec):
    """Encode one side into `(tokens[MAX_UNITS, 52], mask[MAX_UNITS], trait_summary[3])`."""
    raw_units = []
    for item in team_spec.get("units") or ():
        if isinstance(item, dict):
            raw_units.append(
                {
                    "name": str(item["name"]),
                    "star": max(1, min(4, int(item.get("star", 1)))),
                    "row": item.get("row"),
                    "col": item.get("col"),
                }
            )
        else:
            nm, st = item[0], int(item[1])
            row = item[2] if len(item) >= 4 else None
            col = item[3] if len(item) >= 4 else None
            raw_units.append({"name": str(nm), "star": max(1, min(4, st)), "row": row, "col": col})

    # Append explicit dummy tokens if `num_dummies` exceeds explicit `trait_dummy` entries
    existing_dummies = sum(1 for u in raw_units if u["name"] == "trait_dummy")
    extra_dummies = max(0, int(team_spec.get("num_dummies") or 0) - existing_dummies)
    for _ in range(extra_dummies):
        raw_units.append({"name": "trait_dummy", "star": 1, "row": 0, "col": 2})

    raw_units = raw_units[:MAX_UNITS]
    placements = dict(default_layout_for_team(raw_units))
    bound_items = _normalize_team_items(raw_units, team_spec.get("items") or ())

    tokens = np.zeros((MAX_UNITS, UNIT_FEAT_DIM), dtype=np.float32)
    mask = np.zeros((MAX_UNITS,), dtype=np.float32)  # 1.0 = valid unit, 0.0 = padding

    for i, u in enumerate(raw_units):
        nm = u["name"]
        st = u["star"]
        r, c = placements[i]
        mask[i] = 1.0
        if nm == "trait_dummy":
            tokens[i, DUMMY_IDX] = 1.0
        else:
            tokens[i, TROOP_TO_IDX.get(nm, UNKNOWN_IDX)] = 1.0
        tokens[i, 31] = st / 4.0
        tokens[i, 32] = 1.0 if st >= 3 else 0.0
        tokens[i, 33] = 1.0 if st >= 2 else 0.0
        tokens[i, 34] = r / 3.0
        tokens[i, 35] = c / 4.0
        tokens[i, 36] = 1.0 if r == 0 else 0.0
        tokens[i, 37] = 1.0 if (r == 3 and c in (0, 4)) else 0.0
        for eq in bound_items.get(i, ()):
            tokens[i, 38 + EQ_TO_IDX[eq]] = 1.0
        role = troop_role(nm)
        tokens[i, 50] = 1.0 if role in ("front", "mid") else 0.0
        tokens[i, 51] = 1.0 if "assassin" in TROOP_TRAITS.get(nm, ()) else 0.0

    # Trait summary: (active_tiers / 8, has_4trait_or_6, tank_or_ace_active)
    names = [u["name"] for u in raw_units if u["name"] != "trait_dummy"]
    tc = trait_counts(names)
    if str(team_spec.get("ruler") or "") == "barbarian_king":
        tc["clan"] = tc.get("clan", 0) + 1
    for tr, ex in (team_spec.get("extra_traits") or {}).items():
        tc[tr] = tc.get(tr, 0) + int(ex)
    tiers = sum((3 if v >= 6 else (2 if v >= 4 else (1 if v >= 2 else 0))) for v in tc.values())
    has_big = 1.0 if any(v >= 4 for v in tc.values()) else 0.0
    has_core = 1.0 if (tc.get("tank", 0) >= 2 or tc.get("ace", 0) >= 2 or tc.get("noble", 0) >= 2) else 0.0
    return tokens, mask, (min(1.0, tiers / 8.0), has_big, has_core)


def encode_matchup_spatial(team_a_spec, team_b_spec, match_modifier="none"):
    """Encode a full 2D Hex matchup into `(tok_a, mask_a, tok_b, mask_b, glob)`."""
    tok_a, mask_a, sum_a = _encode_side_tokens(team_a_spec)
    tok_b, mask_b, sum_b = _encode_side_tokens(team_b_spec)

    glob = np.zeros((GLOBAL_FEAT_DIM,), dtype=np.float32)
    ra = RULER_TO_IDX.get(str(team_a_spec.get("ruler") or "royale_king"), 0)
    rb = RULER_TO_IDX.get(str(team_b_spec.get("ruler") or "royale_king"), 0)
    glob[ra] = 1.0
    glob[5 + rb] = 1.0
    glob[10] = min(1.0, float(team_a_spec.get("rounds_lost") or 0) / 6.0)
    glob[11] = min(1.0, float(team_b_spec.get("rounds_lost") or 0) / 6.0)
    glob[12] = min(1.0, float(team_a_spec.get("undead_kos") or 0) / 20.0)
    glob[13] = min(1.0, float(team_b_spec.get("undead_kos") or 0) / 20.0)

    mod = normalize_modifier_id(match_modifier)
    if mod in MOD_ORDER:
        glob[14 + MOD_ORDER.index(mod)] = 1.0
    else:
        glob[14 + len(MOD_ORDER)] = 1.0

    sum_base = 14 + len(MOD_ORDER) + 1
    glob[sum_base + 0], glob[sum_base + 1], glob[sum_base + 2] = sum_a
    glob[sum_base + 3], glob[sum_base + 4], glob[sum_base + 5] = sum_b
    return tok_a, mask_a, tok_b, mask_b, glob


def signed_damage_to_bin(damage_to_a, damage_to_b):
    """Map combat HP losses `(damage_to_a, damage_to_b)` to bin index `0..14` (`-7..+7`)."""
    signed = int(damage_to_b) - int(damage_to_a)
    clamped = max(-7, min(7, signed))
    return clamped + 7


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _softmax(x):
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


class SpatialCombatSurrogate:
    """Fast CPU ONNX runtime for the P3 2D Set-Transformer Combat Surrogate."""

    def __init__(self, model_path=DEFAULT_SPATIAL_MODEL, num_threads=2):
        self.model_path = model_path
        self._sess = None
        if model_path and os.path.isfile(model_path):
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = int(num_threads)
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
                self._sess = ort.InferenceSession(
                    model_path, sess_options=opts, providers=["CPUExecutionProvider"]
                )
                logger.info(f"[P3] SpatialCombatSurrogate ONNX ready ({model_path})")
            except Exception as e:
                logger.warning(f"[P3] Failed to load SpatialCombatSurrogate ({e})")
                self._sess = None

    @property
    def ready(self):
        return self._sess is not None

    def predict_batch(self, matchups):
        """Predict `win_prob`, full 15-bin damage distribution, expected HP loss & Goblin elixir."""
        if not self.ready or not matchups:
            return []
        ta_list, ma_list, tb_list, mb_list, g_list = [], [], [], [], []
        for m in matchups:
            ta, ma, tb, mb, g = encode_matchup_spatial(
                m["team_a"], m["team_b"], match_modifier=m.get("modifier", "none")
            )
            ta_list.append(ta)
            ma_list.append(ma)
            tb_list.append(tb)
            mb_list.append(mb)
            g_list.append(g)

        g_arr = np.stack(g_list, axis=0)
        # Gracefully adapt if loading a legacy 24-dim ONNX backup model
        try:
            exp_gdim = self._sess.get_inputs()[4].shape[1]
            if isinstance(exp_gdim, int) and exp_gdim == _LEGACY_GLOBAL_DIM and g_arr.shape[1] != _LEGACY_GLOBAL_DIM:
                legacy_g = np.zeros((g_arr.shape[0], _LEGACY_GLOBAL_DIM), dtype=np.float32)
                legacy_g[:, :17] = g_arr[:, :17]
                legacy_g[:, 17] = np.clip(g_arr[:, 17 : 14 + len(MOD_ORDER) + 1].sum(axis=1), 0.0, 1.0)
                legacy_g[:, 18:24] = g_arr[:, 14 + len(MOD_ORDER) + 1 : 14 + len(MOD_ORDER) + 7]
                g_arr = legacy_g
        except Exception:
            pass

        feeds = {
            "team_a": np.stack(ta_list, axis=0),
            "mask_a": np.stack(ma_list, axis=0),
            "team_b": np.stack(tb_list, axis=0),
            "mask_b": np.stack(mb_list, axis=0),
            "globals": g_arr,
        }
        win_logits, dmg_logits, gob_pred = self._sess.run(None, feeds)
        win_probs = _sigmoid(win_logits.reshape(-1))
        dmg_probs = _softmax(dmg_logits)
        bins_arr = np.arange(-7, 8, dtype=np.float32)

        results = []
        for i in range(len(matchups)):
            dp = dmg_probs[i]
            exp_dmg_to_a = float(np.sum(dp[:7] * np.arange(7, 0, -1, dtype=np.float32)))
            exp_dmg_to_b = float(np.sum(dp[8:] * np.arange(1, 8, dtype=np.float32)))
            exp_signed = float(np.sum(dp * bins_arr))
            results.append(
                {
                    "win_prob": float(win_probs[i]),
                    "dmg_probs": dp.tolist(),
                    "expected_dmg_to_a": round(exp_dmg_to_a, 3),
                    "expected_dmg_to_b": round(exp_dmg_to_b, 3),
                    "expected_signed_dmg": round(exp_signed, 3),
                    "goblin_elixir_a": float(max(0.0, gob_pred[i, 0])),
                    "goblin_elixir_b": float(max(0.0, gob_pred[i, 1])),
                }
            )
        return results

    def predict_one(self, team_a_spec, team_b_spec, match_modifier="none"):
        out = self.predict_batch(
            [{"team_a": team_a_spec, "team_b": team_b_spec, "modifier": match_modifier}]
        )
        return out[0] if out else None
