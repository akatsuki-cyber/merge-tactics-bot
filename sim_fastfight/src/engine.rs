//! Deterministic 2D Hex Combat Engine (`dt = 0.1s`, 8x5 arena, 12 traits, 12 bound items).
//! Mirrors `sim/combat_2d.py` specification-for-specification.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::data::*;

pub const ROWS_PER_SIDE: usize = 4;
pub const COLS: usize = 5;
pub const TOTAL_ROWS: usize = 8;
pub const HEX_ROW_STEP: f64 = 0.8660254037844386;
pub const DT: f64 = 0.1;
pub const MAX_TICKS: usize = 300;
pub const FRENZY_START_TICK: usize = 150;
pub const FRENZY_MULT: f64 = 1.65;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UnitInput {
    pub name: String,
    #[serde(default = "default_star")]
    pub star: usize,
    #[serde(default)]
    pub row: Option<usize>,
    #[serde(default)]
    pub col: Option<usize>,
    #[serde(default)]
    pub tile: Option<String>,
    #[serde(default)]
    pub card_level: Option<i32>,
}

fn default_star() -> usize {
    1
}

fn default_ruler() -> String {
    "royale_king".to_string()
}

fn default_modifier() -> String {
    "none".to_string()
}

fn default_seed() -> u64 {
    42
}

fn default_ability_time_scale() -> f64 {
    1.0
}

#[derive(Clone, Debug, Deserialize)]
pub struct TeamInput {
    #[serde(default)]
    pub units: Vec<UnitInput>,
    #[serde(default)]
    pub items: Vec<Value>,
    #[serde(default)]
    pub extra_traits: HashMap<String, i32>,
    #[serde(default = "default_ruler")]
    pub ruler: String,
    #[serde(default)]
    pub rounds_lost: i32,
    #[serde(default)]
    pub undead_kos: i32,
    #[serde(default)]
    pub num_dummies: usize,
    #[serde(default)]
    pub card_level: Option<i32>,
    #[serde(default)]
    pub special_tiles: HashMap<String, String>,
}

#[derive(Clone, Debug, Deserialize)]
pub struct BattleInput {
    pub team_a: TeamInput,
    pub team_b: TeamInput,
    #[serde(default = "default_modifier")]
    pub modifier: String,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default = "default_ability_time_scale")]
    pub ability_time_scale: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct BattleOutput {
    pub winner: String,
    pub survivors_a: usize,
    pub survivors_b: usize,
    pub damage_to_a: usize,
    pub damage_to_b: usize,
    pub kos_a: usize,
    pub kos_b: usize,
    pub goblin_elixir_a: usize,
    pub goblin_elixir_b: usize,
    pub hp_frac_a: f64,
    pub hp_frac_b: f64,
    pub duration_s: f64,
    pub score: f64,
}

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

#[inline]
fn hex_to_world(row_global: usize, col: usize) -> (f64, f64) {
    let x = (col as f64) + if (row_global & 1) == 1 { 0.5 } else { 0.0 };
    let y = (row_global as f64) * HEX_ROW_STEP;
    (x, y)
}

#[inline]
fn side_row_to_global(row: usize, is_team_a: bool) -> usize {
    let r = row.min(ROWS_PER_SIDE - 1);
    if is_team_a {
        3 - r
    } else {
        4 + r
    }
}

#[inline]
fn dist2d(x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    (x2 - x1).hypot(y2 - y1)
}

#[inline]
fn point_to_segment_dist(px: f64, py: f64, ax: f64, ay: f64, bx: f64, by: f64) -> f64 {
    let vx = bx - ax;
    let vy = by - ay;
    let wx = px - ax;
    let wy = py - ay;
    let c1 = vx * wx + vy * wy;
    if c1 <= 0.0 {
        return (px - ax).hypot(py - ay);
    }
    let c2 = vx * vx + vy * vy;
    if c2 <= c1 {
        return (px - bx).hypot(py - by);
    }
    let t = c1 / c2;
    (px - (ax + t * vx)).hypot(py - (ay + t * vy))
}

#[derive(Clone, Debug)]
struct Unit2D {
    name: String,
    side: u8, // 0 = A, 1 = B
    star: usize,
    x: f64,
    y: f64,
    max_hp: f64,
    hp: f64,
    shield: f64,
    tank_shield: f64,
    dmg: f64,
    hit_speed: f64,
    as_mult: f64,
    range_hex: f64,
    move_speed: f64,
    ability: Ability,
    ability_cd: f64,
    ability_val: f64,
    lifesteal: f64,
    dmg_reduction: f64,
    clan_heal: f64,
    clan_haste: f64,
    ass_kill_as: f64,
    is_forest: bool,
    forest_cloak_cd: f64,
    blaster_hex_bonus: f64,
    ranger_per_hit: f64,
    superstar_step: usize,
    warrior_as: f64,
    warrior_ms: f64,
    is_summon: bool,
    is_dummy: bool,
    is_building: bool,
    cursed_tile: bool,
    // Runtime state
    atk_cd: f64,
    abil_timer: f64,
    cast_lock_timer: f64,
    stun_timer: f64,
    slow_timer: f64,
    cloak_timer: f64,
    clan_haste_timer: f64,
    ass_haste_timer: f64,
    jar_haste_timer: f64,
    cape_haste_timer: f64,
    ranger_stacks: usize,
    goblin_hits: i32,
    inferno_target_idx: Option<usize>,
    inferno_hits: usize,
    clan_triggered: bool,
    demolisher_done: bool,
    mp_pancake_done: bool,
    aq_cloak_done: bool,
    last_stand_applied: bool,
    // Equipment
    shield_hits: i32,
    shield_knockback_stun: f64,
    lance_hits: i32,
    lance_dmg_mult: f64,
    lance_stun: f64,
    leg_lance_ko: bool,
    axe_hits: i32,
    leg_axe_hits: i32,
    harpoon_ready: bool,
    jar_on_ko: bool,
    wings_on_ko: bool,
    cloak_cape_ready: bool,
    dagger_hits: i32,
}

fn default_layout_for_team(units: &[UnitInput]) -> Vec<(usize, usize)> {
    let mut used: HashSet<(usize, usize)> = HashSet::new();
    let mut out = Vec::with_capacity(units.len());
    let f_cols = [2usize, 1, 3, 0, 4];
    let b_cols = [0usize, 4, 2, 1, 3];

    let pick = |order: &[(usize, usize)], used_set: &mut HashSet<(usize, usize)>| -> (usize, usize) {
        for &pos in order {
            if !used_set.contains(&pos) {
                used_set.insert(pos);
                return pos;
            }
        }
        for r in 0..ROWS_PER_SIDE {
            for c in 0..COLS {
                if !used_set.contains(&(r, c)) {
                    used_set.insert((r, c));
                    return (r, c);
                }
            }
        }
        (0, 2)
    };

    for u in units {
        if let (Some(r), Some(c)) = (u.row, u.col) {
            let pos = (r.min(3), c.min(4));
            used.insert(pos);
            out.push(pos);
            continue;
        }
        let spec = troop_spec(&u.name);
        let mut order: Vec<(usize, usize)> = Vec::with_capacity(15);
        match spec.role {
            Role::Front => {
                for &c in &f_cols { order.push((0, c)); }
                for &c in &f_cols { order.push((1, c)); }
            }
            Role::Mid => {
                for &c in &f_cols { order.push((1, c)); }
                for &c in &f_cols { order.push((0, c)); }
                for &c in &f_cols { order.push((2, c)); }
            }
            Role::Back => {
                for &c in &b_cols { order.push((3, c)); }
                for &c in &b_cols { order.push((2, c)); }
            }
        }
        out.push(pick(&order, &mut used));
    }
    out
}

fn apply_equipment(unit: &mut Unit2D, eq_raw: &str) {
    match normalize_equipment(eq_raw) {
        "pekka_sword" => {
            unit.dmg *= 1.50;
            unit.lifesteal = unit.lifesteal.max(0.30);
        }
        "maidens_shield" => {
            unit.shield += 0.10 * unit.max_hp;
            unit.shield_hits += 5;
        }
        "legendary_shield" => {
            unit.shield_hits += 5;
            unit.shield_knockback_stun = unit.shield_knockback_stun.max(0.8);
        }
        "princes_lance" => {
            unit.lance_hits += 3;
            unit.lance_dmg_mult = unit.lance_dmg_mult.max(0.10);
            unit.lance_stun = unit.lance_stun.max(0.5);
        }
        "legendary_lance" => {
            unit.leg_lance_ko = true;
        }
        "valkyries_axe" => {
            unit.axe_hits += 3;
        }
        "legendary_axe" => {
            unit.leg_axe_hits += 5;
        }
        "fishermans_hook" => {
            unit.harpoon_ready = true;
        }
        "lumberjacks_jar" => {
            unit.as_mult *= 1.10;
            unit.jar_on_ko = true;
        }
        "battle_healers_blessing" => {
            unit.shield += 0.10 * unit.max_hp;
            unit.wings_on_ko = true;
        }
        "archer_queens_cape" => {
            unit.cloak_cape_ready = true;
        }
        "duchess_dagger" => {
            unit.dagger_hits += 8;
        }
        _ => {}
    }
}

fn parse_item_entry(val: &Value) -> Option<(String, Option<usize>, Option<String>)> {
    match val {
        Value::String(s) => Some((s.clone(), None, None)),
        Value::Array(arr) if !arr.is_empty() => {
            let eq = arr[0].as_str()?.to_string();
            if arr.len() >= 2 {
                if let Some(idx) = arr[1].as_u64() {
                    return Some((eq, Some(idx as usize), None));
                }
                if let Some(nm) = arr[1].as_str() {
                    return Some((eq, None, Some(nm.to_string())));
                }
            }
            Some((eq, None, None))
        }
        Value::Object(map) => {
            let eq = map
                .get("item")
                .or_else(|| map.get("id"))
                .and_then(|v| v.as_str())?
                .to_string();
            let idx = map.get("unit_idx").and_then(|v| v.as_u64()).map(|n| n as usize);
            let nm = map.get("bearer").and_then(|v| v.as_str()).map(|s| s.to_string());
            Some((eq, idx, nm))
        }
        _ => None,
    }
}

fn build_team(team_in: &TeamInput, side: u8, match_modifier: &str) -> Vec<Unit2D> {
    let mod_id = normalize_modifier(match_modifier);
    let is_a = side == 0;
    let placements = default_layout_for_team(&team_in.units);

    let mut special_tiles: HashMap<(usize, usize), &'static str> = HashMap::new();
    for (k, v) in &team_in.special_tiles {
        if let Some(nt) = normalize_tile(v) {
            let parts: Vec<&str> = k.split(',').collect();
            if parts.len() == 2 {
                if let (Ok(r), Ok(c)) = (parts[0].trim().parse::<usize>(), parts[1].trim().parse::<usize>()) {
                    special_tiles.insert((r, c), nt);
                }
            }
        }
    }

    let mut counts: HashMap<&str, i32> = HashMap::new();
    let mut distinct_names: HashSet<&str> = HashSet::new();
    for u in &team_in.units {
        let cname = if u.name == "stab_goblin" { "goblin" } else { u.name.as_str() };
        if cname != "trait_dummy" && !is_building_id(cname) && distinct_names.insert(cname) {
            let spec = troop_spec(cname);
            for &tr in spec.traits {
                *counts.entry(tr).or_insert(0) += 1;
            }
        }
    }
    if team_in.ruler == "barbarian_king" {
        *counts.entry("clan").or_insert(0) += 1;
    }
    for (tr, &ex) in &team_in.extra_traits {
        *counts.entry(tr.as_str()).or_insert(0) += ex;
    }

    let get_step = |k: &str| trait_step(*counts.get(k).unwrap_or(&0));
    let ace_s = get_step("ace");
    let ass_s = get_step("assassin");
    let bla_s = get_step("blaster");
    let cln_s = get_step("clan");
    let for_s = get_step("forest");
    let gob_s = get_step("goblin");
    let nob_s = get_step("noble");
    let ran_s = get_step("ranger");
    let sup_s = get_step("superstar");
    let tnk_s = get_step("tank");
    let und_s = get_step("undead");
    let war_s = get_step("warrior");

    let ruler_as = 1.0 + if team_in.ruler == "barbarian_king" {
        0.15 * (team_in.rounds_lost as f64)
    } else {
        0.0
    };
    let undead_mult = 1.0 + UNDEAD_KO[und_s] * (team_in.undead_kos as f64);

    let has_explicit_tile = team_in.units.iter().any(|u| u.tile.is_some()) || !special_tiles.is_empty();
    let mod_default_tile: Option<(&'static str, (usize, usize))> = match mod_id {
        "tile_training" => Some(("jump", (0, 2))),
        "cursed_tile" => Some(("cursed", (0, 2))),
        "invisibility_tile" => Some(("invisibility", (3, 2))),
        _ => None,
    };
    let mut mod_tile_idx: Option<usize> = None;
    if let Some((_, (tr, tc))) = mod_default_tile {
        if !has_explicit_tile {
            mod_tile_idx = (0..team_in.units.len())
                .filter(|&i| {
                    let nm = team_in.units[i].name.as_str();
                    nm != "trait_dummy" && !is_building_id(nm)
                })
                .min_by_key(|&i| {
                    let (pr, pc) = placements[i];
                    (pr.abs_diff(tr) + pc.abs_diff(tc), i)
                });
        }
    }

    let mut units: Vec<Unit2D> = Vec::with_capacity(team_in.units.len() + team_in.num_dummies + 4);
    for (idx, u_in) in team_in.units.iter().enumerate() {
        let cname = if u_in.name == "stab_goblin" { "goblin" } else { u_in.name.as_str() };
        let st = u_in.star.clamp(1, 4);
        let spec = troop_spec(cname);
        let is_dummy = cname == "trait_dummy" || cname == "the_echo";
        let is_building = is_building_id(cname);
        let (mut hp, mut dmg, hit_spd) = if is_building {
            building_star_stats(cname, st).unwrap_or((spec.hp, spec.dmg, spec.hit_speed))
        } else {
            (
                if is_dummy { spec.hp } else { spec.hp * STAR_HP_MULT[st] },
                if is_dummy { 0.0 } else { spec.dmg * STAR_DMG_MULT[st] },
                spec.hit_speed,
            )
        };
        if !is_dummy && !is_building {
            let lvl_sc = card_level_scale(u_in.card_level.or(team_in.card_level));
            if (lvl_sc - 1.0).abs() > 1e-12 {
                hp *= lvl_sc;
                dmg *= lvl_sc;
            }
        }
        let mut as_mult = if is_building { 1.0 } else { ruler_as };
        let mut shield = 0.0;
        let mut tank_shield = 0.0;
        let mut lifesteal = 0.0;
        let mut dmg_red = 0.0;
        let mut rng_hex = spec.range_hex;
        let mut abil_cd = spec.ability_cd;
        let mut abil_val = spec.ability_val;

        let has_trait = |t: &str| spec.traits.contains(&t);
        let is_ass = has_trait("assassin");

        if cname == "dark_prince" {
            shield += 0.25 * hp;
        }
        if cname == "elixir_collector" {
            abil_cd = [10.0, 8.0, 5.0, 3.0][st - 1];
        }
        if spec.ability == Ability::MpPancake {
            abil_cd = [12.0, 12.0, 10.0, 8.0, 6.0][st];
        } else if spec.ability == Ability::RgCloak {
            abil_cd = [5.0, 5.0, 4.0, 3.0, 1.0][st];
        } else if spec.ability == Ability::GobElixir {
            let base_hits = [6, 6, 5, 4, 3][st];
            abil_val = (base_hits - GOBLIN_HIT_REDUCTION[gob_s]).max(2) as f64;
        }

        if has_trait("ace") && ace_s > 0 {
            dmg *= 1.0 + ACE_DMG[ace_s];
            lifesteal = ACE_LS[ace_s];
        }
        if has_trait("blaster") && bla_s > 0 {
            rng_hex += 1.0;
        }
        if has_trait("forest") && for_s > 0 {
            as_mult *= 1.0 + FOREST_AS[for_s];
        }
        if has_trait("goblin") && gob_s > 0 {
            as_mult *= 1.0 + GOBLIN_AS[gob_s];
        }
        if has_trait("noble") && nob_s > 0 {
            dmg *= 1.0 + NOBLE_DMG[nob_s];
            dmg_red = NOBLE_DR[nob_s];
        }
        if has_trait("tank") && tnk_s > 0 {
            tank_shield = hp * TANK_SHIELD[tnk_s];
        }
        if has_trait("undead") && und_s > 0 {
            hp *= undead_mult;
            dmg *= undead_mult;
        }

        let (row_loc, col_loc) = placements[idx];
        let mut unit_tile: Option<&'static str> = u_in
            .tile
            .as_deref()
            .and_then(normalize_tile)
            .or_else(|| special_tiles.get(&(row_loc, col_loc)).copied());
        if unit_tile.is_none() && mod_tile_idx == Some(idx) {
            unit_tile = mod_default_tile.map(|(t, _)| t);
        }

        let col_g = if is_a { col_loc } else { COLS - 1 - col_loc };
        let mut row_g = side_row_to_global(row_loc, is_a);
        if unit_tile == Some("wormhole") && !is_dummy && !is_building {
            row_g = (TOTAL_ROWS - 1) - row_g;
        }
        let (mut wx, mut wy) = hex_to_world(row_g, col_g);
        if (is_ass || unit_tile == Some("jump")) && !is_dummy && !is_building {
            let leap_row = if is_a { TOTAL_ROWS - 1 } else { 0 };
            let (lx, ly) = hex_to_world(leap_row, col_g);
            wx = lx;
            wy = ly;
        }

        let start_cloak = if unit_tile == Some("invisibility") && !is_dummy { 5.0 } else { 0.0 };
        let is_cursed = unit_tile == Some("cursed") && !is_dummy && !is_building;
        if is_cursed {
            dmg *= 1.50;
        }

        let sup_step = if has_trait("superstar") { sup_s } else { 0 };
        let start_abil = if sup_step > 0 && abil_cd > 0.0 {
            abil_cd * SUPER_PRECHARGE[sup_step]
        } else {
            0.0
        };

        units.push(Unit2D {
            name: cname.to_string(),
            side,
            star: st,
            x: wx,
            y: wy,
            max_hp: hp,
            hp,
            shield,
            tank_shield,
            dmg,
            hit_speed: hit_spd,
            as_mult,
            range_hex: rng_hex,
            move_speed: spec.move_speed,
            ability: spec.ability,
            ability_cd: abil_cd,
            ability_val: abil_val,
            lifesteal,
            dmg_reduction: dmg_red,
            clan_heal: CLAN_HEAL[cln_s],
            clan_haste: CLAN_HASTE[cln_s],
            ass_kill_as: if is_ass { ASS_KILL_AS[ass_s] } else { 0.0 },
            is_forest: has_trait("forest"),
            forest_cloak_cd: if has_trait("forest") { FOREST_CLOAK_CD[for_s] } else { 0.0 },
            blaster_hex_bonus: if has_trait("blaster") { BLASTER_HEX[bla_s] } else { 0.0 },
            ranger_per_hit: if has_trait("ranger") { RANGER_AS[ran_s] } else { 0.0 },
            superstar_step: sup_step,
            warrior_as: if has_trait("warrior") { WARRIOR_AS[war_s] } else { 0.0 },
            warrior_ms: if has_trait("warrior") { WARRIOR_MS[war_s] } else { 0.0 },
            is_summon: false,
            is_dummy,
            is_building,
            cursed_tile: is_cursed,
            atk_cd: 0.0,
            abil_timer: start_abil,
            cast_lock_timer: 0.0,
            stun_timer: 0.0,
            slow_timer: 0.0,
            cloak_timer: start_cloak,
            clan_haste_timer: 0.0,
            ass_haste_timer: 0.0,
            jar_haste_timer: 0.0,
            cape_haste_timer: 0.0,
            ranger_stacks: 0,
            goblin_hits: 0,
            inferno_target_idx: None,
            inferno_hits: 0,
            clan_triggered: false,
            demolisher_done: false,
            mp_pancake_done: false,
            aq_cloak_done: false,
            last_stand_applied: false,
            shield_hits: 0,
            shield_knockback_stun: 0.0,
            lance_hits: 0,
            lance_dmg_mult: 0.0,
            lance_stun: 0.0,
            leg_lance_ko: false,
            axe_hits: 0,
            leg_axe_hits: 0,
            harpoon_ready: false,
            jar_on_ko: false,
            wings_on_ko: false,
            cloak_cape_ready: false,
            dagger_hits: 0,
        });
    }

    // Ace Captain receives 3x Ace bonus
    let real_indices: Vec<usize> = (0..units.len())
        .filter(|&i| !units[i].is_dummy && !units[i].is_building)
        .collect();
    if ace_s > 0 && !real_indices.is_empty() {
        let cap_idx = *real_indices
            .iter()
            .max_by(|&&a, &&b| {
                let sa = units[a].max_hp + 6.0 * (units[a].dmg / units[a].hit_speed.max(0.2));
                let sb = units[b].max_hp + 6.0 * (units[b].dmg / units[b].hit_speed.max(0.2));
                sa.total_cmp(&sb).then_with(|| b.cmp(&a))
            })
            .unwrap();
        if troop_spec(&units[cap_idx].name).traits.contains(&"ace") {
            units[cap_idx].dmg /= 1.0 + ACE_DMG[ace_s];
        }
        units[cap_idx].dmg *= 1.0 + 3.0 * ACE_DMG[ace_s];
        units[cap_idx].lifesteal = 3.0 * ACE_LS[ace_s];
    }

    // Bind equipment items to specific bearers (with DPS/HP fallback)
    if !real_indices.is_empty() && !team_in.items.is_empty() {
        let mut by_dps = real_indices.clone();
        by_dps.sort_by(|&a, &b| {
            let da = units[a].dmg / units[a].hit_speed.max(0.2);
            let db = units[b].dmg / units[b].hit_speed.max(0.2);
            db.total_cmp(&da)
        });
        let mut by_hp = real_indices.clone();
        by_hp.sort_by(|&a, &b| {
            let ha = units[a].max_hp + units[a].tank_shield;
            let hb = units[b].max_hp + units[b].tank_shield;
            hb.total_cmp(&ha)
        });
        let mut dps_i = 0usize;
        let mut hp_i = 0usize;

        for val in &team_in.items {
            if let Some((eq_raw, b_idx, b_name)) = parse_item_entry(val) {
                let eq_norm = normalize_equipment(&eq_raw).to_string();
                let mut chosen: Option<usize> = None;
                if let Some(i) = b_idx {
                    if i < units.len() && !units[i].is_dummy && !units[i].is_building {
                        chosen = Some(i);
                    }
                }
                if chosen.is_none() {
                    if let Some(ref nm) = b_name {
                        chosen = real_indices
                            .iter()
                            .copied()
                            .filter(|&i| units[i].name == *nm)
                            .max_by_key(|&i| units[i].star);
                    }
                }
                let idx_target = chosen.unwrap_or_else(|| {
                    if is_tank_item(&eq_norm) {
                        let pick = by_hp[hp_i % by_hp.len()];
                        hp_i += 1;
                        pick
                    } else {
                        let pick = by_dps[dps_i % by_dps.len()];
                        dps_i += 1;
                        pick
                    }
                });
                apply_equipment(&mut units[idx_target], &eq_norm);
            }
        }
    }

    // Modifier `bebida_monstruosa` / `monster_drink`: lowest-HP real troop gains +100% HP and +50% DMG!
    if mod_id == "bebida_monstruosa" && !real_indices.is_empty() {
        let m_idx = *real_indices
            .iter()
            .min_by(|&&a, &&b| {
                units[a]
                    .max_hp
                    .total_cmp(&units[b].max_hp)
                    .then_with(|| units[a].name.cmp(&units[b].name))
            })
            .unwrap();
        units[m_idx].max_hp *= 2.0;
        units[m_idx].hp *= 2.0;
        units[m_idx].dmg *= 1.50;
    }

    // Extra Trait Dummies (including `trait_dummy` modifier)
    let existing_dummies = units.iter().filter(|u| u.is_dummy).count();
    let target_dummies = team_in.num_dummies
        + if mod_id == "trait_dummy" && existing_dummies == 0 && team_in.num_dummies == 0 {
            1
        } else {
            0
        };
    let extra_dummies = target_dummies.saturating_sub(existing_dummies);
    let d_cols = [2usize, 1, 3, 0, 4];
    for d_i in 0..extra_dummies {
        let dc = d_cols[d_i % 5];
        let col_g = if is_a { dc } else { COLS - 1 - dc };
        let row_g = side_row_to_global(0, is_a);
        let (wx, wy) = hex_to_world(row_g, col_g);
        units.push(Unit2D {
            name: "trait_dummy".to_string(),
            side,
            star: 1,
            x: wx,
            y: wy,
            max_hp: 950.0,
            hp: 950.0,
            shield: 0.0,
            tank_shield: 0.0,
            dmg: 0.0,
            hit_speed: 99.0,
            as_mult: 1.0,
            range_hex: 1.0,
            move_speed: 0.0,
            ability: Ability::None,
            ability_cd: 0.0,
            ability_val: 0.0,
            lifesteal: 0.0,
            dmg_reduction: 0.0,
            clan_heal: CLAN_HEAL[cln_s],
            clan_haste: CLAN_HASTE[cln_s],
            ass_kill_as: 0.0,
            is_forest: false,
            forest_cloak_cd: 0.0,
            blaster_hex_bonus: 0.0,
            ranger_per_hit: 0.0,
            superstar_step: 0,
            warrior_as: 0.0,
            warrior_ms: 0.0,
            is_summon: false,
            is_dummy: true,
            is_building: false,
            cursed_tile: false,
            atk_cd: 0.0,
            abil_timer: 0.0,
            cast_lock_timer: 0.0,
            stun_timer: 0.0,
            slow_timer: 0.0,
            cloak_timer: 0.0,
            clan_haste_timer: 0.0,
            ass_haste_timer: 0.0,
            jar_haste_timer: 0.0,
            cape_haste_timer: 0.0,
            ranger_stacks: 0,
            goblin_hits: 0,
            inferno_target_idx: None,
            inferno_hits: 0,
            clan_triggered: false,
            demolisher_done: false,
            mp_pancake_done: false,
            aq_cloak_done: false,
            last_stand_applied: false,
            shield_hits: 0,
            shield_knockback_stun: 0.0,
            lance_hits: 0,
            lance_dmg_mult: 0.0,
            lance_stun: 0.0,
            leg_lance_ko: false,
            axe_hits: 0,
            leg_axe_hits: 0,
            harpoon_ready: false,
            jar_on_ko: false,
            wings_on_ko: false,
            cloak_cape_ready: false,
            dagger_hits: 0,
        });
    }

    units
}

fn pick_target(units: &[Unit2D], attacker_idx: usize) -> Option<usize> {
    let att = &units[attacker_idx];
    let enemy_side = 1 - att.side;
    let is_princess = att.ability == Ability::PrincessAoe;

    let mut best_vis: Option<(usize, f64, f64)> = None;
    let mut best_any: Option<(usize, f64, f64)> = None;

    for (i, d) in units.iter().enumerate() {
        if d.side != enemy_side || d.hp <= 0.0 {
            continue;
        }
        let dist = dist2d(att.x, att.y, d.x, d.y);
        let better = |cur: Option<(usize, f64, f64)>| -> bool {
            match cur {
                None => true,
                Some((_, bd, bhp)) => {
                    if is_princess {
                        (dist > bd) || ((dist - bd).abs() < 1e-12 && d.hp < bhp)
                    } else {
                        (dist < bd) || ((dist - bd).abs() < 1e-12 && d.hp < bhp)
                    }
                }
            }
        };
        if d.cloak_timer <= 0.0 {
            if better(best_vis) {
                best_vis = Some((i, dist, d.hp));
            }
        }
        if better(best_any) {
            best_any = Some((i, dist, d.hp));
        }
    }

    best_vis.or(best_any).map(|(i, _, _)| i)
}

fn apply_hit(
    units: &mut [Unit2D],
    att_idx: usize,
    tgt_idx: usize,
    raw_dmg: f64,
    mut stun_s: f64,
    kos: &mut [usize; 2],
) -> bool {
    if units[tgt_idx].hp <= 0.0 {
        return false;
    }

    if units[tgt_idx].shield_hits > 0 {
        units[tgt_idx].shield_hits -= 1;
        let kb_stun = units[tgt_idx].shield_knockback_stun;
        if kb_stun > 0.0
            && units[att_idx].hp > 0.0
            && units[att_idx].tank_shield <= 0.0
            && units[att_idx].shield_hits <= 0
        {
            units[att_idx].stun_timer = units[att_idx].stun_timer.max(kb_stun);
        }
        return false;
    }

    let mut dmg = raw_dmg * (1.0 - units[tgt_idx].dmg_reduction);
    if units[tgt_idx].tank_shield > 0.0 {
        let absorbed = units[tgt_idx].tank_shield.min(dmg);
        units[tgt_idx].tank_shield -= absorbed;
        dmg -= absorbed;
        if units[tgt_idx].tank_shield > 0.0 {
            stun_s = 0.0;
        }
    }

    if stun_s > 0.0 && units[tgt_idx].stun_timer < stun_s {
        units[tgt_idx].stun_timer = stun_s;
    }

    if dmg > 0.0 && units[tgt_idx].shield > 0.0 {
        let absorbed = units[tgt_idx].shield.min(dmg);
        units[tgt_idx].shield -= absorbed;
        dmg -= absorbed;
    }

    if dmg <= 0.0 {
        return false;
    }

    units[tgt_idx].hp -= dmg;
    let att_ls = units[att_idx].lifesteal;
    if att_ls > 0.0 && units[att_idx].hp > 0.0 {
        let max_h = units[att_idx].max_hp;
        units[att_idx].hp = (units[att_idx].hp + dmg * att_ls).min(max_h);
    }

    let tgt_side = units[tgt_idx].side;
    let att_side = units[att_idx].side;
    let tx = units[tgt_idx].x;
    let ty = units[tgt_idx].y;

    // Below-50% HP triggers
    if units[tgt_idx].hp > 0.0 && units[tgt_idx].hp <= 0.5 * units[tgt_idx].max_hp {
        let clan_heal = units[tgt_idx].clan_heal;
        if clan_heal > 0.0
            && !units
                .iter()
                .any(|a| a.side == tgt_side && a.clan_triggered)
        {
            for a in units.iter_mut() {
                if a.side == tgt_side {
                    a.clan_triggered = true;
                    if a.hp > 0.0 {
                        a.hp = (a.hp + a.max_hp * clan_heal).min(a.max_hp);
                        a.clan_haste_timer = 3.0;
                    }
                }
            }
        }
        if units[tgt_idx].ability == Ability::AqCloak && !units[tgt_idx].aq_cloak_done {
            units[tgt_idx].aq_cloak_done = true;
            units[tgt_idx].cloak_timer = units[tgt_idx].cloak_timer.max(2.0);
            let boost = units[tgt_idx].ability_val;
            units[tgt_idx].dmg *= 1.0 + boost;
        }
        if units[tgt_idx].cloak_cape_ready {
            units[tgt_idx].cloak_cape_ready = false;
            units[tgt_idx].cloak_timer = units[tgt_idx].cloak_timer.max(5.0);
            units[tgt_idx].cape_haste_timer = 5.0;
        }
        if units[tgt_idx].ability == Ability::Demolisher && !units[tgt_idx].demolisher_done {
            units[tgt_idx].demolisher_done = true;
            let blast = units[tgt_idx].dmg * units[tgt_idx].ability_val;
            for e in units.iter_mut() {
                if e.side == att_side && e.hp > 0.0 && dist2d(tx, ty, e.x, e.y) <= 2.2 {
                    e.hp -= blast * (1.0 - e.dmg_reduction);
                }
            }
        }
    }

    if units[tgt_idx].hp <= 0.0 {
        kos[att_side as usize] += 1;
        if units[att_idx].ass_kill_as > 0.0 {
            units[att_idx].ass_haste_timer = 3.0;
        }
        let jar = units[tgt_idx].jar_on_ko;
        let wings = units[tgt_idx].wings_on_ko;
        let is_bomb = units[tgt_idx].ability == Ability::DeathBomb;
        let bomb_dmg = if is_bomb {
            units[tgt_idx].dmg * units[tgt_idx].ability_val
        } else {
            0.0
        };
        if jar || wings {
            for a in units.iter_mut() {
                if a.side == tgt_side && a.hp > 0.0 && dist2d(tx, ty, a.x, a.y) <= 2.5 {
                    if jar {
                        a.jar_haste_timer = 5.0;
                    }
                    if wings {
                        a.hp = (a.hp + 500.0).min(a.max_hp);
                    }
                }
            }
        }
        if is_bomb {
            for e in units.iter_mut() {
                if e.side == att_side && e.hp > 0.0 && dist2d(tx, ty, e.x, e.y) <= 2.3 {
                    e.hp -= bomb_dmg * (1.0 - e.dmg_reduction);
                }
            }
        }
        if units[tgt_idx].cursed_tile {
            let cursed_blast = 0.25 * units[tgt_idx].max_hp;
            for e in units.iter_mut() {
                if e.side == att_side && e.hp > 0.0 && dist2d(tx, ty, e.x, e.y) <= 2.0 {
                    e.hp -= cursed_blast * (1.0 - e.dmg_reduction);
                }
            }
        }
        return true;
    }

    false
}

fn spawn_skeletons(units: &mut Vec<Unit2D>, owner_idx: usize, count: usize) {
    let side = units[owner_idx].side;
    let star = units[owner_idx].star;
    let ox_base = units[owner_idx].x;
    let oy_base = units[owner_idx].y;
    let base_hp = 240.0 * STAR_HP_MULT[star];
    let base_dmg = 52.0 * STAR_DMG_MULT[star];
    let offsets = [(-0.6, 0.3), (0.6, 0.3), (0.0, -0.5)];
    for i in 0..count {
        let (dx, dy) = offsets[i % offsets.len()];
        units.push(Unit2D {
            name: "skeleton".to_string(),
            side,
            star,
            x: (ox_base + dx).clamp(0.0, 4.5),
            y: (oy_base + dy).clamp(0.0, 7.0 * HEX_ROW_STEP),
            max_hp: base_hp,
            hp: base_hp,
            shield: 0.0,
            tank_shield: 0.0,
            dmg: base_dmg,
            hit_speed: 1.25,
            as_mult: 1.0,
            range_hex: 1.3,
            move_speed: 1.55,
            ability: Ability::None,
            ability_cd: 0.0,
            ability_val: 0.0,
            lifesteal: 0.0,
            dmg_reduction: 0.0,
            clan_heal: 0.0,
            clan_haste: 0.0,
            ass_kill_as: 0.0,
            is_forest: false,
            forest_cloak_cd: 0.0,
            blaster_hex_bonus: 0.0,
            ranger_per_hit: 0.0,
            superstar_step: 0,
            warrior_as: 0.0,
            warrior_ms: 0.0,
            is_summon: true,
            is_dummy: false,
            is_building: false,
            cursed_tile: false,
            atk_cd: 0.0,
            abil_timer: 0.0,
            cast_lock_timer: 0.0,
            stun_timer: 0.0,
            slow_timer: 0.0,
            cloak_timer: 0.0,
            clan_haste_timer: 0.0,
            ass_haste_timer: 0.0,
            jar_haste_timer: 0.0,
            cape_haste_timer: 0.0,
            ranger_stacks: 0,
            goblin_hits: 0,
            inferno_target_idx: None,
            inferno_hits: 0,
            clan_triggered: false,
            demolisher_done: false,
            mp_pancake_done: false,
            aq_cloak_done: false,
            last_stand_applied: false,
            shield_hits: 0,
            shield_knockback_stun: 0.0,
            lance_hits: 0,
            lance_dmg_mult: 0.0,
            lance_stun: 0.0,
            leg_lance_ko: false,
            axe_hits: 0,
            leg_axe_hits: 0,
            harpoon_ready: false,
            jar_on_ko: false,
            wings_on_ko: false,
            cloak_cape_ready: false,
            dagger_hits: 0,
        });
    }
}

pub fn simulate_combat(input: &BattleInput) -> BattleOutput {
    let mut rng = SplitMix64::new(input.seed);
    let mut units = build_team(&input.team_a, 0, &input.modifier);
    let team_b = build_team(&input.team_b, 1, &input.modifier);
    units.extend(team_b);

    let has_a = units.iter().any(|u| u.side == 0);
    let has_b = units.iter().any(|u| u.side == 1);
    if !has_a && !has_b {
        return BattleOutput {
            winner: "draw".to_string(),
            survivors_a: 0,
            survivors_b: 0,
            damage_to_a: 0,
            damage_to_b: 0,
            kos_a: 0,
            kos_b: 0,
            goblin_elixir_a: 0,
            goblin_elixir_b: 0,
            hp_frac_a: 0.0,
            hp_frac_b: 0.0,
            duration_s: 0.0,
            score: 0.0,
        };
    }

    // Fisherman's Hook opening pull
    let n_init = units.len();
    for i in 0..n_init {
        if units[i].harpoon_ready && units[i].hp > 0.0 {
            units[i].harpoon_ready = false;
            let side = units[i].side;
            let ux = units[i].x;
            let uy = units[i].y;
            let victim_opt = (0..n_init)
                .filter(|&j| units[j].side != side && units[j].hp > 0.0 && !units[j].is_dummy)
                .max_by(|&a, &b| {
                    dist2d(ux, uy, units[a].x, units[a].y)
                        .total_cmp(&dist2d(ux, uy, units[b].x, units[b].y))
                        .then_with(|| b.cmp(&a))
                });
            if let Some(v_idx) = victim_opt {
                if units[v_idx].tank_shield <= 0.0 && units[v_idx].shield_hits <= 0 {
                    let dx = units[v_idx].x - ux;
                    let dy = units[v_idx].y - uy;
                    let d = dx.hypot(dy);
                    if d > 1.2 {
                        units[v_idx].x = ux + (dx / d) * 1.1;
                        units[v_idx].y = uy + (dy / d) * 1.1;
                    }
                    units[v_idx].slow_timer = units[v_idx].slow_timer.max(2.0);
                }
            }
        }
    }

    let init_hp_a = units
        .iter()
        .filter(|u| u.side == 0 && !u.is_dummy)
        .map(|u| u.max_hp)
        .sum::<f64>()
        .max(1.0);
    let init_hp_b = units
        .iter()
        .filter(|u| u.side == 1 && !u.is_dummy)
        .map(|u| u.max_hp)
        .sum::<f64>()
        .max(1.0);

    let mut kos = [0usize; 2];
    let mut gob_elx = [0usize; 2];
    let mut forest_timer = [0.0f64; 2];
    let forest_cd = [
        units
            .iter()
            .find(|u| u.side == 0 && u.forest_cloak_cd > 0.0)
            .map(|u| u.forest_cloak_cd)
            .unwrap_or(0.0),
        units
            .iter()
            .find(|u| u.side == 1 && u.forest_cloak_cd > 0.0)
            .map(|u| u.forest_cloak_cd)
            .unwrap_or(0.0),
    ];

    let mut ticks_run = 0usize;
    let mod_id = normalize_modifier(&input.modifier);
    let is_last_stand = mod_id == "ultimo_esfuerzo";
    let ability_time_scale = input.ability_time_scale.max(0.0);

    for tick in 0..MAX_TICKS {
        let alive_a_any = units.iter().any(|u| u.side == 0 && u.hp > 0.0);
        let alive_b_any = units.iter().any(|u| u.side == 1 && u.hp > 0.0);
        if !alive_a_any || !alive_b_any {
            break;
        }
        ticks_run = tick + 1;
        let t_sec = (tick as f64) * DT;
        let frenzy = if tick >= FRENZY_START_TICK {
            FRENZY_MULT
        } else {
            1.0
        };

        if is_last_stand {
            for s in 0u8..2 {
                let mut only_idx: Option<usize> = None;
                let mut count = 0usize;
                for (i, u) in units.iter().enumerate() {
                    if u.side == s && u.hp > 0.0 && !u.is_dummy && !u.is_summon && !u.is_building {
                        count += 1;
                        only_idx = Some(i);
                    }
                }
                if count == 1 {
                    if let Some(idx) = only_idx {
                        if !units[idx].last_stand_applied {
                            units[idx].last_stand_applied = true;
                            units[idx].dmg *= 2.0;
                        }
                    }
                }
            }
        }

        for s in 0usize..2 {
            if forest_cd[s] > 0.0 {
                forest_timer[s] += DT;
                if forest_timer[s] >= forest_cd[s] {
                    forest_timer[s] -= forest_cd[s];
                    let weak_opt = (0..units.len())
                        .filter(|&i| {
                            units[i].side == (s as u8) && units[i].hp > 0.0 && units[i].is_forest
                        })
                        .min_by(|&a, &b| units[a].hp.total_cmp(&units[b].hp));
                    if let Some(w_idx) = weak_opt {
                        units[w_idx].cloak_timer = units[w_idx].cloak_timer.max(2.0);
                    }
                }
            }
        }

        let order: [u8; 2] = if tick % 2 == 0 { [0, 1] } else { [1, 0] };
        let n_tick = units.len();

        for &active_side in &order {
            let enemy_side = 1 - active_side;
            for i in 0..n_tick {
                if units[i].side != active_side || units[i].hp <= 0.0 || units[i].is_dummy {
                    continue;
                }
                units[i].cloak_timer = (units[i].cloak_timer - DT).max(0.0);
                units[i].clan_haste_timer = (units[i].clan_haste_timer - DT).max(0.0);
                units[i].ass_haste_timer = (units[i].ass_haste_timer - DT).max(0.0);
                units[i].jar_haste_timer = (units[i].jar_haste_timer - DT).max(0.0);
                units[i].cape_haste_timer = (units[i].cape_haste_timer - DT).max(0.0);
                units[i].slow_timer = (units[i].slow_timer - DT).max(0.0);
                if units[i].cursed_tile {
                    units[i].hp -= 0.05 * units[i].max_hp * DT;
                    if units[i].hp <= 0.0 {
                        let cursed_blast = 0.25 * units[i].max_hp;
                        let (ux, uy) = (units[i].x, units[i].y);
                        for e in units.iter_mut() {
                            if e.side == enemy_side && e.hp > 0.0 && dist2d(ux, uy, e.x, e.y) <= 2.0 {
                                e.hp -= cursed_blast * (1.0 - e.dmg_reduction);
                            }
                        }
                        continue;
                    }
                }
                if units[i].stun_timer > 0.0 {
                    units[i].stun_timer = (units[i].stun_timer - DT).max(0.0);
                    continue;
                }
                if units[i].cast_lock_timer > 0.0 {
                    units[i].cast_lock_timer = (units[i].cast_lock_timer - DT).max(0.0);
                    continue;
                }
                if units[i].ability == Ability::Collector && units[i].ability_cd > 0.0 {
                    units[i].abil_timer += DT;
                    if units[i].abil_timer >= units[i].ability_cd {
                        units[i].abil_timer -= units[i].ability_cd;
                        gob_elx[active_side as usize] += 1;
                    }
                    continue;
                }
                if units[i].is_building && units[i].ability == Ability::SummonSkels && units[i].ability_cd > 0.0 {
                    units[i].abil_timer += DT;
                    if units[i].abil_timer >= units[i].ability_cd {
                        units[i].abil_timer -= units[i].ability_cd;
                        let cnt = units[i].ability_val as usize;
                        spawn_skeletons(&mut units, i, cnt);
                    }
                    continue;
                }

                let tgt_idx = match pick_target(&units[..n_tick], i) {
                    Some(t) => t,
                    None => break,
                };

                let dist = dist2d(units[i].x, units[i].y, units[tgt_idx].x, units[tgt_idx].y);
                if dist > units[i].range_hex {
                    if units[i].is_building || units[i].move_speed <= 0.0 {
                        continue;
                    }
                    let mut ms_mult = 1.0 + if t_sec >= 5.0 { units[i].warrior_ms } else { 0.0 };
                    if units[i].slow_timer > 0.0 {
                        ms_mult *= 0.65;
                    }
                    let step = (dist - units[i].range_hex * 0.92).min(units[i].move_speed * ms_mult * DT);
                    if step > 0.0 && dist > 1e-6 {
                        let tx = units[tgt_idx].x;
                        let ty = units[tgt_idx].y;
                        units[i].x += (tx - units[i].x) / dist * step;
                        units[i].y += (ty - units[i].y) / dist * step;
                    }
                    continue;
                }

                let mut eff_as = units[i].as_mult * frenzy;
                if units[i].warrior_as > 0.0 && t_sec >= 5.0 {
                    eff_as *= 1.0 + units[i].warrior_as;
                }
                if units[i].ranger_per_hit > 0.0 && units[i].ranger_stacks > 0 {
                    eff_as *= 1.0 + units[i].ranger_per_hit * (units[i].ranger_stacks as f64);
                }
                if units[i].clan_haste_timer > 0.0 {
                    eff_as *= 1.0 + units[i].clan_haste;
                }
                if units[i].ass_haste_timer > 0.0 {
                    eff_as *= 1.0 + units[i].ass_kill_as;
                }
                if units[i].jar_haste_timer > 0.0 {
                    eff_as *= 1.30;
                }
                if units[i].cape_haste_timer > 0.0 {
                    eff_as *= 1.30;
                }
                if units[i].dagger_hits > 0 {
                    eff_as *= 2.80;
                }
                if units[i].slow_timer > 0.0 {
                    eff_as *= 0.70;
                }

                // Ability tick
                let mut cast_now = false;
                if units[i].ability_cd > 0.0 {
                    units[i].abil_timer += DT;
                    if units[i].abil_timer >= units[i].ability_cd {
                        if units[i].ability == Ability::MpPancake {
                            if !units[i].mp_pancake_done {
                                units[i].mp_pancake_done = true;
                                let max_h = units[i].max_hp;
                                units[i].hp = (units[i].hp + 0.30 * max_h).min(max_h);
                                let boost = units[i].ability_val;
                                units[i].dmg *= 1.0 + boost;
                            }
                        } else {
                            cast_now = true;
                            let sup = units[i].superstar_step;
                            if sup > 0 && rng.next_f64() < SUPER_RECAST[sup] {
                                units[i].abil_timer = units[i].ability_cd * 0.50;
                            } else {
                                units[i].abil_timer = 0.0;
                            }
                        }
                    }
                }

                if cast_now {
                    let ab = units[i].ability;
                    let ab_val = units[i].ability_val;
                    let u_dmg = units[i].dmg;
                    match ab {
                        Ability::SummonSkels => {
                            spawn_skeletons(&mut units, i, ab_val as usize);
                        }
                        Ability::SkCleaveSum => {
                            let (ux, uy) = (units[i].x, units[i].y);
                            let targets: Vec<usize> = (0..n_tick)
                                .filter(|&j| {
                                    units[j].side == enemy_side
                                        && units[j].hp > 0.0
                                        && dist2d(ux, uy, units[j].x, units[j].y) <= 1.9
                                })
                                .collect();
                            for j in targets {
                                apply_hit(&mut units, i, j, u_dmg * 1.15, 0.0, &mut kos);
                            }
                            spawn_skeletons(&mut units, i, ab_val as usize);
                        }
                        Ability::MkJump => {
                            let (tx, ty) = (units[tgt_idx].x, units[tgt_idx].y);
                            units[i].x = tx;
                            units[i].y = ty;
                            let targets: Vec<usize> = (0..n_tick)
                                .filter(|&j| {
                                    units[j].side == enemy_side
                                        && units[j].hp > 0.0
                                        && dist2d(tx, ty, units[j].x, units[j].y) <= 2.0
                                })
                                .collect();
                            for j in targets {
                                apply_hit(&mut units, i, j, u_dmg * ab_val, 0.7, &mut kos);
                            }
                        }
                        Ability::GmRocket => {
                            let (ux, uy) = (units[i].x, units[i].y);
                            let far_idx = (0..n_tick)
                                .filter(|&j| units[j].side == enemy_side && units[j].hp > 0.0)
                                .max_by(|&a, &b| {
                                    dist2d(ux, uy, units[a].x, units[a].y)
                                        .total_cmp(&dist2d(ux, uy, units[b].x, units[b].y))
                                        .then_with(|| b.cmp(&a))
                                })
                                .unwrap_or(tgt_idx);
                            let (fx, fy) = (units[far_idx].x, units[far_idx].y);
                            let targets: Vec<usize> = (0..n_tick)
                                .filter(|&j| {
                                    units[j].side == enemy_side
                                        && units[j].hp > 0.0
                                        && dist2d(fx, fy, units[j].x, units[j].y) <= 1.8
                                })
                                .collect();
                            for j in targets {
                                apply_hit(&mut units, i, j, u_dmg * ab_val, 0.5, &mut kos);
                            }
                        }
                        Ability::DashBurst | Ability::BbDash | Ability::GkDash => {
                            units[i].x = units[tgt_idx].x;
                            units[i].y = units[tgt_idx].y;
                            apply_hit(&mut units, i, tgt_idx, u_dmg * ab_val, 0.4, &mut kos);
                        }
                        Ability::GiantSlam => {
                            apply_hit(&mut units, i, tgt_idx, u_dmg * ab_val, 0.6, &mut kos);
                            if units[tgt_idx].hp > 0.0
                                && units[tgt_idx].tank_shield <= 0.0
                                && units[tgt_idx].shield_hits <= 0
                            {
                                let push_y = if active_side == 0 { 1.0 } else { -1.0 };
                                units[tgt_idx].y = (units[tgt_idx].y + push_y).clamp(0.0, 7.0 * HEX_ROW_STEP);
                            }
                        }
                        Ability::MuskPush => {
                            apply_hit(&mut units, i, tgt_idx, u_dmg * ab_val, 0.5, &mut kos);
                        }
                        Ability::PekkaSweep => {
                            let (ux, uy) = (units[i].x, units[i].y);
                            let targets: Vec<usize> = (0..n_tick)
                                .filter(|&j| {
                                    units[j].side == enemy_side
                                        && units[j].hp > 0.0
                                        && dist2d(ux, uy, units[j].x, units[j].y) <= 1.8
                                })
                                .collect();
                            for j in targets {
                                apply_hit(&mut units, i, j, u_dmg * ab_val, 0.0, &mut kos);
                            }
                        }
                        Ability::RgStun => {
                            apply_hit(&mut units, i, tgt_idx, u_dmg * ab_val, 0.6, &mut kos);
                        }
                        Ability::KnightTaunt => {
                            let max_h = units[i].max_hp;
                            units[i].shield += max_h * ab_val;
                        }
                        Ability::RgCloak => {
                            units[i].cloak_timer = units[i].cloak_timer.max(ab_val);
                        }
                        _ => {}
                    }
                    if ability_time_scale > 0.0 {
                        let cast_t = ability_cast_time(&units[i].name);
                        if cast_t > 0.0 {
                            units[i].cast_lock_timer =
                                units[i].cast_lock_timer.max(cast_t * ability_time_scale);
                            continue;
                        }
                    }
                }

                units[i].atk_cd -= DT * eff_as;
                if units[i].atk_cd > 0.0 {
                    continue;
                }
                units[i].atk_cd += units[i].hit_speed;

                if units[i].dagger_hits > 0 {
                    units[i].dagger_hits -= 1;
                }
                if units[i].ranger_per_hit > 0.0 && units[i].ranger_stacks < 10 {
                    units[i].ranger_stacks += 1;
                }

                let mut hit_dmg = units[i].dmg;
                if units[i].blaster_hex_bonus > 0.0 {
                    hit_dmg *= 1.0 + units[i].blaster_hex_bonus * dist.max(1.0);
                }
                let mut stun_s: f64 = 0.0;
                if units[i].leg_lance_ko {
                    units[i].leg_lance_ko = false;
                    hit_dmg = hit_dmg.max(999_999.0);
                } else if units[i].lance_hits > 0 {
                    units[i].lance_hits -= 1;
                    hit_dmg *= 1.0 + units[i].lance_dmg_mult;
                    stun_s = stun_s.max(units[i].lance_stun);
                }
                if units[i].ability == Ability::PoisonPct {
                    hit_dmg += units[tgt_idx].max_hp * units[i].ability_val;
                } else if units[i].ability == Ability::InfernoRamp {
                    if units[i].inferno_target_idx == Some(tgt_idx) {
                        units[i].inferno_hits += 1;
                    } else {
                        units[i].inferno_target_idx = Some(tgt_idx);
                        units[i].inferno_hits = 1;
                    }
                    let shift = ((units[i].inferno_hits - 1) / 2).min(3);
                    let ramp = ((1usize << shift) as f64).min(units[i].ability_val);
                    hit_dmg *= ramp;
                }
                if units[i].ability == Ability::GobElixir {
                    units[i].goblin_hits += 1;
                    if units[i].goblin_hits >= (units[i].ability_val as i32) {
                        units[i].goblin_hits = 0;
                        let g_elx = [1usize, 1, 2, 4, 8][units[i].star];
                        gob_elx[active_side as usize] += g_elx;
                    }
                }

                let (ux, uy) = (units[i].x, units[i].y);
                let (tx, ty) = (units[tgt_idx].x, units[tgt_idx].y);
                let ab = units[i].ability;
                let ab_val = units[i].ability_val;

                if units[i].leg_axe_hits > 0 {
                    units[i].leg_axe_hits -= 1;
                    let targets: Vec<usize> = (0..n_tick)
                        .filter(|&j| {
                            units[j].side == enemy_side
                                && units[j].hp > 0.0
                                && dist2d(ux, uy, units[j].x, units[j].y) <= 1.9
                        })
                        .collect();
                    for j in targets {
                        apply_hit(&mut units, i, j, hit_dmg * 1.30, stun_s, &mut kos);
                    }
                } else if units[i].axe_hits > 0 {
                    units[i].axe_hits -= 1;
                    let targets: Vec<usize> = (0..n_tick)
                        .filter(|&j| {
                            units[j].side == enemy_side
                                && units[j].hp > 0.0
                                && dist2d(ux, uy, units[j].x, units[j].y) <= 1.9
                        })
                        .collect();
                    for j in targets {
                        apply_hit(&mut units, i, j, hit_dmg * 1.15, stun_s, &mut kos);
                    }
                } else if ab == Ability::AqCloak {
                    let rng_lim = units[i].range_hex + 0.5;
                    let mut in_rng: Vec<(usize, f64)> = (0..n_tick)
                        .filter(|&j| units[j].side == enemy_side && units[j].hp > 0.0)
                        .map(|j| (j, dist2d(ux, uy, units[j].x, units[j].y)))
                        .filter(|&(_, d)| d <= rng_lim)
                        .collect();
                    in_rng.sort_by(|a, b| a.1.total_cmp(&b.1));
                    in_rng.truncate(3);
                    if in_rng.is_empty() {
                        apply_hit(&mut units, i, tgt_idx, hit_dmg, stun_s, &mut kos);
                    } else {
                        for (j, _) in in_rng {
                            apply_hit(&mut units, i, j, hit_dmg, stun_s, &mut kos);
                        }
                    }
                } else if ab == Ability::LinePierce {
                    let dx = tx - ux;
                    let dy = ty - uy;
                    let d = dx.hypot(dy).max(1e-6);
                    let ex = tx + (dx / d) * 2.5;
                    let ey = ty + (dy / d) * 2.5;
                    apply_hit(&mut units, i, tgt_idx, hit_dmg, stun_s, &mut kos);
                    let extra: Vec<usize> = (0..n_tick)
                        .filter(|&j| {
                            j != tgt_idx
                                && units[j].side == enemy_side
                                && units[j].hp > 0.0
                                && point_to_segment_dist(units[j].x, units[j].y, ux, uy, ex, ey) <= 0.72
                        })
                        .collect();
                    for j in extra {
                        apply_hit(&mut units, i, j, hit_dmg * ab_val, 0.0, &mut kos);
                    }
                } else if matches!(ab, Ability::Splash2 | Ability::PrincessAoe | Ability::Cone3) {
                    let rad = if ab == Ability::PrincessAoe { 1.65 } else { 1.45 };
                    let max_extra = if ab == Ability::Cone3 {
                        2
                    } else if ab == Ability::Splash2 {
                        1
                    } else {
                        5
                    };
                    apply_hit(&mut units, i, tgt_idx, hit_dmg, stun_s, &mut kos);
                    let extra: Vec<usize> = (0..n_tick)
                        .filter(|&j| {
                            j != tgt_idx
                                && units[j].side == enemy_side
                                && units[j].hp > 0.0
                                && dist2d(tx, ty, units[j].x, units[j].y) <= rad
                        })
                        .take(max_extra)
                        .collect();
                    for j in extra {
                        apply_hit(&mut units, i, j, hit_dmg * ab_val, 0.0, &mut kos);
                    }
                } else if matches!(ab, Ability::DpCleave | Ability::ValkSpin) {
                    let rad = if ab == Ability::ValkSpin { 1.85 } else { 1.55 };
                    apply_hit(&mut units, i, tgt_idx, hit_dmg, stun_s, &mut kos);
                    let extra: Vec<usize> = (0..n_tick)
                        .filter(|&j| {
                            j != tgt_idx
                                && units[j].side == enemy_side
                                && units[j].hp > 0.0
                                && dist2d(ux, uy, units[j].x, units[j].y) <= rad
                        })
                        .collect();
                    for j in extra {
                        apply_hit(&mut units, i, j, hit_dmg * ab_val, 0.0, &mut kos);
                    }
                } else {
                    apply_hit(&mut units, i, tgt_idx, hit_dmg, stun_s, &mut kos);
                }
            }
        }
    }

    let surv_a = units
        .iter()
        .filter(|u| u.side == 0 && u.hp > 0.0 && !u.is_summon && !u.is_dummy && !u.is_building)
        .count();
    let surv_b = units
        .iter()
        .filter(|u| u.side == 1 && u.hp > 0.0 && !u.is_summon && !u.is_dummy && !u.is_building)
        .count();
    let rem_hp_a = units
        .iter()
        .filter(|u| u.side == 0 && !u.is_summon && !u.is_dummy)
        .map(|u| u.hp.max(0.0))
        .sum::<f64>();
    let rem_hp_b = units
        .iter()
        .filter(|u| u.side == 1 && !u.is_summon && !u.is_dummy)
        .map(|u| u.hp.max(0.0))
        .sum::<f64>();
    let frac_a = rem_hp_a / init_hp_a;
    let frac_b = rem_hp_b / init_hp_b;

    let (winner, dmg_a, dmg_b) = if surv_a > 0 && surv_b == 0 {
        ("A".to_string(), 0, 1 + surv_a)
    } else if surv_b > 0 && surv_a == 0 {
        ("B".to_string(), 1 + surv_b, 0)
    } else if frac_a > frac_b + 1e-6 {
        ("A".to_string(), 0, surv_a.max(1))
    } else if frac_b > frac_a + 1e-6 {
        ("B".to_string(), surv_b.max(1), 0)
    } else {
        ("draw".to_string(), 0, 0)
    };

    let score = if winner == "A" {
        100.0
    } else if winner == "B" {
        -100.0
    } else {
        0.0
    } + 18.0 * ((surv_a as f64) - (surv_b as f64))
        + 35.0 * (frac_a - frac_b);

    let round_n = |v: f64, places: i32| -> f64 {
        let f = 10.0f64.powi(places);
        (v * f).round() / f
    };

    BattleOutput {
        winner,
        survivors_a: surv_a,
        survivors_b: surv_b,
        damage_to_a: dmg_a,
        damage_to_b: dmg_b,
        kos_a: kos[0],
        kos_b: kos[1],
        goblin_elixir_a: gob_elx[0],
        goblin_elixir_b: gob_elx[1],
        hp_frac_a: round_n(frac_a, 4),
        hp_frac_b: round_n(frac_b, 4),
        duration_s: round_n((ticks_run as f64) * DT, 2),
        score: round_n(score, 3),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_unit(name: &str, star: usize, row: usize, col: usize) -> UnitInput {
        UnitInput {
            name: name.to_string(),
            star,
            row: Some(row),
            col: Some(col),
            tile: None,
            card_level: None,
        }
    }

    fn mk_team(units: Vec<UnitInput>) -> TeamInput {
        TeamInput {
            units,
            items: vec![],
            extra_traits: HashMap::new(),
            ruler: "royale_king".to_string(),
            rounds_lost: 0,
            undead_kos: 0,
            num_dummies: 0,
            card_level: None,
            special_tiles: HashMap::new(),
        }
    }

    #[test]
    fn higher_star_wins_cleanly() {
        let a = mk_team(vec![mk_unit("knight", 3, 0, 2), mk_unit("musketeer", 3, 3, 0)]);
        let b = mk_team(vec![mk_unit("knight", 1, 0, 2), mk_unit("musketeer", 1, 3, 0)]);
        let out = simulate_combat(&BattleInput {
            team_a: a,
            team_b: b,
            modifier: "none".to_string(),
            seed: 42,
            ability_time_scale: 1.0,
        });
        assert_eq!(out.winner, "A");
        assert_eq!(out.damage_to_b, 3);
    }

    #[test]
    fn deterministic_same_seed() {
        let a = mk_team(vec![mk_unit("pekka", 2, 0, 2), mk_unit("archer_queen", 2, 3, 4)]);
        let b = mk_team(vec![mk_unit("mega_knight", 2, 0, 2), mk_unit("princess", 2, 3, 0)]);
        let inp = BattleInput {
            team_a: a,
            team_b: b,
            modifier: "ultimo_esfuerzo".to_string(),
            seed: 1337,
            ability_time_scale: 1.0,
        };
        let r1 = simulate_combat(&inp);
        let r2 = simulate_combat(&inp);
        assert_eq!(r1.winner, r2.winner);
        assert_eq!(r1.score, r2.score);
        assert_eq!(r1.duration_s, r2.duration_s);
    }

    #[test]
    fn ability_cast_time_extends_combat_duration() {
        let a = mk_team(vec![mk_unit("mega_knight", 2, 0, 2)]);
        let b = mk_team(vec![mk_unit("mega_knight", 2, 0, 2)]);
        let fast = simulate_combat(&BattleInput {
            team_a: a.clone(),
            team_b: b.clone(),
            modifier: "none".to_string(),
            seed: 7,
            ability_time_scale: 0.0,
        });
        let tempo = simulate_combat(&BattleInput {
            team_a: a,
            team_b: b,
            modifier: "none".to_string(),
            seed: 7,
            ability_time_scale: 1.0,
        });
        assert!(tempo.duration_s > fast.duration_s);
    }

    #[test]
    fn card_level_and_buildings_work() {
        let mut a = mk_team(vec![mk_unit("knight", 2, 0, 2), mk_unit("x_bow", 2, 3, 2)]);
        a.card_level = Some(16);
        let mut b = mk_team(vec![mk_unit("knight", 2, 0, 2)]);
        b.card_level = Some(10);
        let out = simulate_combat(&BattleInput {
            team_a: a,
            team_b: b,
            modifier: "none".to_string(),
            seed: 9,
            ability_time_scale: 1.0,
        });
        assert_eq!(out.winner, "A");
    }
}
