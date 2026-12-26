//! Canonical Season 12 troop stats, traits, abilities, and equipment normalization.
//! Mirrors `sim/combat_2d.py` 1:1.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Front,
    Mid,
    Back,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ability {
    None,
    Splash2,
    Cone3,
    GobElixir,
    PoisonPct,
    DpCleave,
    LinePierce,
    DeathBomb,
    Demolisher,
    MuskPush,
    PekkaSweep,
    ValkSpin,
    DashBurst,
    GiantSlam,
    GmRocket,
    MkJump,
    MpPancake,
    PrincessAoe,
    RgStun,
    SummonSkels,
    AqCloak,
    BbDash,
    GkDash,
    SkCleaveSum,
}

#[derive(Clone, Copy, Debug)]
pub struct TroopSpec {
    pub hp: f64,
    pub dmg: f64,
    pub hit_speed: f64,
    pub range_hex: f64,
    pub move_speed: f64,
    pub ability: Ability,
    pub ability_cd: f64,
    pub ability_val: f64,
    pub role: Role,
    pub traits: &'static [&'static str],
}

pub const STAR_HP_MULT: [f64; 5] = [1.0, 1.0, 1.78, 3.20, 5.75];
pub const STAR_DMG_MULT: [f64; 5] = [1.0, 1.0, 1.75, 3.10, 5.50];

pub const ACE_DMG: [f64; 4] = [0.0, 0.08, 0.15, 0.30];
pub const ACE_LS: [f64; 4] = [0.0, 0.08, 0.15, 0.30];
pub const CLAN_HEAL: [f64; 4] = [0.0, 0.30, 0.50, 1.00];
pub const CLAN_HASTE: [f64; 4] = [0.0, 0.15, 0.30, 0.60];
pub const NOBLE_DMG: [f64; 4] = [0.0, 0.15, 0.30, 0.60];
pub const NOBLE_DR: [f64; 4] = [0.0, 0.15, 0.30, 0.60];
pub const BLASTER_HEX: [f64; 4] = [0.0, 0.10, 0.15, 0.30];
pub const ASS_KILL_AS: [f64; 4] = [0.0, 0.50, 1.00, 2.00];
pub const RANGER_AS: [f64; 4] = [0.0, 0.05, 0.08, 0.12];
pub const TANK_SHIELD: [f64; 4] = [0.0, 0.50, 1.00, 2.00];
pub const UNDEAD_KO: [f64; 4] = [0.0, 0.01, 0.02, 0.04];
pub const WARRIOR_AS: [f64; 4] = [0.0, 0.30, 0.60, 1.20];
pub const WARRIOR_MS: [f64; 4] = [0.0, 0.25, 0.45, 0.70];
pub const FOREST_AS: [f64; 4] = [0.0, 0.15, 0.30, 0.60];
pub const FOREST_CLOAK_CD: [f64; 4] = [0.0, 4.5, 3.5, 2.5];
pub const SUPER_PRECHARGE: [f64; 4] = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
pub const SUPER_RECAST: [f64; 4] = [0.0, 0.50, 0.50, 0.50];
pub const GOBLIN_AS: [f64; 4] = [0.0, 0.10, 0.22, 0.40];
pub const GOBLIN_HIT_REDUCTION: [i32; 4] = [0, 1, 2, 3];

pub fn trait_step(count: i32) -> usize {
    if count >= 6 {
        3
    } else if count >= 4 {
        2
    } else if count >= 2 {
        1
    } else {
        0
    }
}

pub fn normalize_equipment(eq: &str) -> &str {
    match eq {
        "equipment_sword" => "pekka_sword",
        "equipment_shield" => "maidens_shield",
        "equipment_lance" => "princes_lance",
        "equipment_harpoon" => "fishermans_hook",
        "equipment_axe" => "valkyries_axe",
        "equipment_potion" => "lumberjacks_jar",
        "equipment_wings" => "battle_healers_blessing",
        "equipment_cloak" => "archer_queens_cape",
        "legendary_equipment_shield" => "legendary_shield",
        "legendary_equipment_lance" => "legendary_lance",
        "legendary_equipment_axe" => "legendary_axe",
        "legendary_equipment_dagger" => "duchess_dagger",
        other => other,
    }
}

pub fn is_tank_item(eq: &str) -> bool {
    matches!(
        eq,
        "maidens_shield"
            | "legendary_shield"
            | "fishermans_hook"
            | "lumberjacks_jar"
            | "battle_healers_blessing"
    )
}

pub fn troop_spec(name: &str) -> TroopSpec {
    match name {
        // 2 Elixir
        "archer" => TroopSpec {
            hp: 610.0, dmg: 78.0, hit_speed: 1.15, range_hex: 4.5, move_speed: 1.40,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Back, traits: &["clan", "ranger"],
        },
        "barbarian" => TroopSpec {
            hp: 960.0, dmg: 102.0, hit_speed: 1.25, range_hex: 1.4, move_speed: 1.55,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Front, traits: &["clan", "assassin"],
        },
        "bomber" => TroopSpec {
            hp: 680.0, dmg: 126.0, hit_speed: 1.75, range_hex: 3.6, move_speed: 1.35,
            ability: Ability::Splash2, ability_cd: 0.0, ability_val: 0.70,
            role: Role::Back, traits: &["undead", "blaster"],
        },
        "firecracker" => TroopSpec {
            hp: 640.0, dmg: 108.0, hit_speed: 1.75, range_hex: 4.2, move_speed: 1.40,
            ability: Ability::Cone3, ability_cd: 0.0, ability_val: 0.60,
            role: Role::Back, traits: &["forest", "blaster"],
        },
        "goblin" => TroopSpec {
            hp: 720.0, dmg: 104.0, hit_speed: 1.15, range_hex: 1.4, move_speed: 1.75,
            ability: Ability::GobElixir, ability_cd: 0.0, ability_val: 6.0,
            role: Role::Mid, traits: &["goblin", "assassin"],
        },
        "knight" => TroopSpec {
            hp: 1220.0, dmg: 92.0, hit_speed: 1.35, range_hex: 1.4, move_speed: 1.45,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Front, traits: &["noble", "tank"],
        },
        "spear_goblin" => TroopSpec {
            hp: 560.0, dmg: 84.0, hit_speed: 1.35, range_hex: 3.5, move_speed: 1.50,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Back, traits: &["goblin", "blaster"],
        },
        // 3 Elixir
        "dart_goblin" => TroopSpec {
            hp: 650.0, dmg: 76.0, hit_speed: 0.83, range_hex: 4.4, move_speed: 1.55,
            ability: Ability::PoisonPct, ability_cd: 0.0, ability_val: 0.020,
            role: Role::Back, traits: &["goblin", "ranger"],
        },
        "dark_prince" => TroopSpec {
            hp: 1180.0, dmg: 132.0, hit_speed: 1.30, range_hex: 1.5, move_speed: 1.65,
            ability: Ability::DpCleave, ability_cd: 0.0, ability_val: 0.70,
            role: Role::Front, traits: &["ace", "warrior"],
        },
        "executioner" => TroopSpec {
            hp: 1050.0, dmg: 128.0, hit_speed: 1.60, range_hex: 4.0, move_speed: 1.35,
            ability: Ability::LinePierce, ability_cd: 0.0, ability_val: 0.85,
            role: Role::Back, traits: &["ace", "blaster"],
        },
        "giant_skeleton" => TroopSpec {
            hp: 1520.0, dmg: 115.0, hit_speed: 1.50, range_hex: 1.4, move_speed: 1.30,
            ability: Ability::DeathBomb, ability_cd: 0.0, ability_val: 3.80,
            role: Role::Front, traits: &["undead", "tank"],
        },
        "goblin_demolisher" => TroopSpec {
            hp: 1040.0, dmg: 118.0, hit_speed: 1.35, range_hex: 3.2, move_speed: 1.45,
            ability: Ability::Demolisher, ability_cd: 0.0, ability_val: 2.20,
            role: Role::Mid, traits: &["goblin", "warrior"],
        },
        "magic_archer" => TroopSpec {
            hp: 720.0, dmg: 92.0, hit_speed: 1.10, range_hex: 4.8, move_speed: 1.40,
            ability: Ability::LinePierce, ability_cd: 0.0, ability_val: 0.75,
            role: Role::Back, traits: &["forest", "ranger"],
        },
        "musketeer" => TroopSpec {
            hp: 984.0, dmg: 98.0, hit_speed: 1.10, range_hex: 4.4, move_speed: 1.40,
            ability: Ability::MuskPush, ability_cd: 3.5, ability_val: 1.25,
            role: Role::Back, traits: &["noble", "ranger"],
        },
        "pekka" => TroopSpec {
            hp: 1396.0, dmg: 340.0, hit_speed: 2.30, range_hex: 1.5, move_speed: 1.25,
            ability: Ability::PekkaSweep, ability_cd: 4.5, ability_val: 1.45,
            role: Role::Front, traits: &["ace", "superstar"],
        },
        "royal_ghost" => TroopSpec {
            hp: 860.0, dmg: 108.0, hit_speed: 1.60, range_hex: 1.4, move_speed: 1.60,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Mid, traits: &["undead", "assassin"],
        },
        "valkyrie" => TroopSpec {
            hp: 1354.0, dmg: 135.0, hit_speed: 1.40, range_hex: 1.5, move_speed: 1.45,
            ability: Ability::ValkSpin, ability_cd: 0.0, ability_val: 0.75,
            role: Role::Front, traits: &["clan", "warrior"],
        },
        // 4 Elixir
        "bandit" => TroopSpec {
            hp: 1080.0, dmg: 162.0, hit_speed: 1.10, range_hex: 1.4, move_speed: 1.75,
            ability: Ability::DashBurst, ability_cd: 4.0, ability_val: 1.70,
            role: Role::Mid, traits: &["forest", "assassin"],
        },
        "giant" => TroopSpec {
            hp: 1820.0, dmg: 122.0, hit_speed: 1.65, range_hex: 1.4, move_speed: 1.25,
            ability: Ability::GiantSlam, ability_cd: 5.0, ability_val: 1.50,
            role: Role::Front, traits: &["clan", "tank"],
        },
        "goblin_machine" => TroopSpec {
            hp: 1242.0, dmg: 112.0, hit_speed: 1.35, range_hex: 1.5, move_speed: 1.40,
            ability: Ability::GmRocket, ability_cd: 4.5, ability_val: 2.20,
            role: Role::Front, traits: &["goblin", "superstar"],
        },
        "mega_knight" => TroopSpec {
            hp: 1655.0, dmg: 110.0, hit_speed: 1.66, range_hex: 1.6, move_speed: 1.40,
            ability: Ability::MkJump, ability_cd: 4.5, ability_val: 1.40,
            role: Role::Front, traits: &["ace", "tank"],
        },
        "mini_pekka" => TroopSpec {
            hp: 1120.0, dmg: 245.0, hit_speed: 1.55, range_hex: 1.4, move_speed: 1.55,
            ability: Ability::MpPancake, ability_cd: 12.0, ability_val: 0.25,
            role: Role::Mid, traits: &["ace", "assassin"],
        },
        "princess" => TroopSpec {
            hp: 661.0, dmg: 176.0, hit_speed: 2.10, range_hex: 5.6, move_speed: 1.35,
            ability: Ability::PrincessAoe, ability_cd: 0.0, ability_val: 0.65,
            role: Role::Back, traits: &["noble", "blaster"],
        },
        "royal_giant" => TroopSpec {
            hp: 1540.0, dmg: 148.0, hit_speed: 1.55, range_hex: 3.6, move_speed: 1.30,
            ability: Ability::RgStun, ability_cd: 4.0, ability_val: 1.40,
            role: Role::Front, traits: &["noble", "superstar"],
        },
        "witch" => TroopSpec {
            hp: 840.0, dmg: 98.0, hit_speed: 1.30, range_hex: 4.2, move_speed: 1.35,
            ability: Ability::SummonSkels, ability_cd: 4.5, ability_val: 2.0,
            role: Role::Back, traits: &["undead", "superstar"],
        },
        // 5 Elixir
        "archer_queen" => TroopSpec {
            hp: 906.0, dmg: 108.0, hit_speed: 1.15, range_hex: 4.8, move_speed: 1.45,
            ability: Ability::AqCloak, ability_cd: 0.0, ability_val: 0.45,
            role: Role::Back, traits: &["clan", "superstar"],
        },
        "boss_bandit" => TroopSpec {
            hp: 1580.0, dmg: 165.0, hit_speed: 1.25, range_hex: 1.5, move_speed: 1.70,
            ability: Ability::BbDash, ability_cd: 4.5, ability_val: 1.55,
            role: Role::Front, traits: &["forest", "tank"],
        },
        "golden_knight" => TroopSpec {
            hp: 1280.0, dmg: 149.0, hit_speed: 1.15, range_hex: 1.4, move_speed: 1.70,
            ability: Ability::GkDash, ability_cd: 4.0, ability_val: 1.65,
            role: Role::Front, traits: &["noble", "warrior"],
        },
        "skeleton_king" => TroopSpec {
            hp: 1620.0, dmg: 150.0, hit_speed: 1.45, range_hex: 1.5, move_speed: 1.40,
            ability: Ability::SkCleaveSum, ability_cd: 5.0, ability_val: 2.0,
            role: Role::Front, traits: &["undead", "warrior"],
        },
        // Special objects
        "trait_dummy" => TroopSpec {
            hp: 950.0, dmg: 0.0, hit_speed: 99.0, range_hex: 1.0, move_speed: 0.0,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Front, traits: &[],
        },
        "skeleton" => TroopSpec {
            hp: 240.0, dmg: 52.0, hit_speed: 1.25, range_hex: 1.3, move_speed: 1.55,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Mid, traits: &[],
        },
        _ => TroopSpec {
            hp: 900.0, dmg: 100.0, hit_speed: 1.35, range_hex: 1.5, move_speed: 1.45,
            ability: Ability::None, ability_cd: 0.0, ability_val: 0.0,
            role: Role::Mid, traits: &[],
        },
    }
}
