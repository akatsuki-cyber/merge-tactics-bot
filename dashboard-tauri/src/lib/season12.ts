import rawCatalog from "../data/wikiCatalog.json";
import type { AppLanguage, LabTeam, LabUnit } from "./types";
import { resolveWikiImage, resolveWikiImageReq } from "./wikiAssets";

export interface WikiTroop {
  id: string;
  name_en: string;
  name_fr: string;
  short: string;
  cost: number;
  role: "front" | "mid" | "back";
  traits: string[];
  image: string;
  seasons: number[];
  availableInS12: boolean;
  simulatable: boolean;
}

export interface WikiEquipment {
  id: string;
  name_en: string;
  name_fr: string;
  tier: "T1" | "T2" | "T3";
  category: "combat" | "emblem" | "retired";
  image: string;
  seasons: number[];
  availableInS12: boolean;
  simulatable: boolean;
}

export interface WikiTrait {
  id: string;
  name_en: string;
  name_fr: string;
  image: string;
  seasons: number[];
  availableInS12: boolean;
  simulatable: boolean;
}

export interface WikiModifier {
  id: string;
  name_en: string;
  name_fr: string;
  image: string | null;
  seasons: number[];
  availableInS12: boolean;
  simulatable: boolean;
  reason_locked: string | null;
}

export interface WikiRuler {
  id: string;
  name_en: string;
  name_fr: string;
  image: string;
}

export interface WikiCatalogData {
  currentSeason: number;
  seasons: number[];
  source: string;
  troops: WikiTroop[];
  equipment: WikiEquipment[];
  traits: WikiTrait[];
  modifiers: WikiModifier[];
  rulers: WikiRuler[];
}

export const WIKI_CATALOG = rawCatalog as WikiCatalogData;
export const WIKI_TROOPS: WikiTroop[] = WIKI_CATALOG.troops.map((t) => ({
  ...t,
  image: resolveWikiImageReq(t.image),
}));
export const WIKI_EQUIPMENT: WikiEquipment[] = WIKI_CATALOG.equipment.map((e) => ({
  ...e,
  image: resolveWikiImageReq(e.image),
}));
export const WIKI_TRAITS: WikiTrait[] = WIKI_CATALOG.traits.map((tr) => ({
  ...tr,
  image: resolveWikiImageReq(tr.image),
}));
export const WIKI_MODIFIERS: WikiModifier[] = WIKI_CATALOG.modifiers.map((m) => ({
  ...m,
  image: resolveWikiImage(m.image),
}));
export const WIKI_RULERS: WikiRuler[] = WIKI_CATALOG.rulers.map((r) => ({
  ...r,
  image: resolveWikiImageReq(r.image),
}));
export const WIKI_SEASONS: number[] = WIKI_CATALOG.seasons;

export const WIKI_TROOP_MAP: Record<string, WikiTroop> = Object.fromEntries(
  WIKI_TROOPS.map((t) => [t.id, t])
);
export const WIKI_EQUIP_MAP: Record<string, WikiEquipment> = Object.fromEntries(
  WIKI_EQUIPMENT.map((e) => [e.id, e])
);
export const WIKI_TRAIT_MAP: Record<string, WikiTrait> = Object.fromEntries(
  WIKI_TRAITS.map((tr) => [tr.id, tr])
);
export const WIKI_MOD_MAP: Record<string, WikiModifier> = Object.fromEntries(
  WIKI_MODIFIERS.map((m) => [m.id, m])
);
export const WIKI_RULER_MAP: Record<string, WikiRuler> = Object.fromEntries(
  WIKI_RULERS.map((r) => [r.id, r])
);

export function localizedWikiName(
  item: { name_fr: string; name_en: string } | undefined,
  lang: AppLanguage = "fr",
  fallback = ""
): string {
  if (!item) return fallback;
  return lang === "fr" ? item.name_fr : item.name_en;
}

const EXTRA_MODIFIER_NAMES: Record<string, { fr: string; en: string }> = {
  none: { fr: "Aucun modificateur", en: "No modifier" },
  bebida_monstruosa: { fr: "Boisson Monstrueuse", en: "Monster Drink" },
  monster_drink: { fr: "Boisson Monstrueuse", en: "Monster Drink" },
  ultimo_esfuerzo: { fr: "Dernier Survivant", en: "Last Stand" },
  last_stand: { fr: "Dernier Survivant", en: "Last Stand" },
  invita_la_casa: { fr: "La Maison Régale", en: "First Free" },
  first_free: { fr: "La Maison Régale", en: "First Free" },
  negocios_fructiferos: { fr: "Affaires Fructueuses", en: "Smart Trade" },
  smart_trade: { fr: "Affaires Fructueuses", en: "Smart Trade" },
  orbes_por_doquier: { fr: "Orbes Partout", en: "Orb Galore" },
  orb_galore: { fr: "Orbes Partout", en: "Orb Galore" },
  el_banco_de_pandora: { fr: "Banc de Pandore", en: "Pandora's Bench" },
  pandoras_bench: { fr: "Banc de Pandore", en: "Pandora's Bench" },
  echo_bench: { fr: "Banc Écho", en: "Echo Bench" },
  mystery_shop: { fr: "Boutique Mystère", en: "Mystery Shop" },
  trait_training: { fr: "Entraînement aux traits", en: "Trait Training" },
  youre_mine: { fr: "Tu es à moi", en: "You're Mine" },
  you_are_mine: { fr: "Tu es à moi", en: "You're Mine" },
  trait_gift: { fr: "Cadeau de trait", en: "Trait Gift" },
  merge_training: { fr: "Entraînement à la fusion", en: "Merge Training" },
  trade_training: { fr: "Entraînement au commerce", en: "Trade Training" },
  equipment_training: { fr: "Entraînement à l'équipement", en: "Equipment Training" },
  tile_training: { fr: "Entraînement aux cases", en: "Tile Training" },
  jump_tile: { fr: "Case de Saut", en: "Jump Tile" },
  building_training: { fr: "Entraînement aux bâtiments", en: "Building Training" },
  trait_dummy: { fr: "Mannequin spécial", en: "Trait Dummy" },
  first_choice: { fr: "Premier choix", en: "First Choice" },
  cursed_tile: { fr: "Case Maudite", en: "Cursed Tile" },
  invisibility_tile: { fr: "Case d'Invisibilité", en: "Invisibility Tile" },
};

export function localizeModifierName(
  modId: string | null | undefined,
  lang: AppLanguage = "fr",
  fallback?: string
): string {
  const key = (modId || "none").trim().toLowerCase().replace(/\s+/g, "_");
  const wiki = WIKI_MOD_MAP[key];
  if (wiki) return localizedWikiName(wiki, lang, fallback || key);
  const extra = EXTRA_MODIFIER_NAMES[key];
  if (extra) return lang === "fr" ? extra.fr : extra.en;
  if (fallback) {
    const fbKey = fallback.trim().toLowerCase().replace(/\s+/g, "_");
    const fbExtra = EXTRA_MODIFIER_NAMES[fbKey];
    if (fbExtra) return lang === "fr" ? fbExtra.fr : fbExtra.en;
    return fallback;
  }
  return key.replace(/_/g, " ");
}

// Backwards-compatible exports used by tauri.ts & AutopsyView.tsx
export interface TroopMeta {
  id: string;
  label: string;
  short: string;
  cost: number;
  role: "front" | "mid" | "back";
  traits: string[];
  image: string;
}

export const SEASON12_TROOPS: TroopMeta[] = WIKI_TROOPS.filter((t) => t.simulatable).map(
  (t) => ({
    id: t.id,
    label: t.name_en,
    short: t.short,
    cost: t.cost,
    role: t.role,
    traits: t.traits,
    image: t.image,
  })
);

export const TROOP_MAP: Record<string, TroopMeta> = Object.fromEntries(
  WIKI_TROOPS.map((t) => [
    t.id,
    {
      id: t.id,
      label: t.name_en,
      short: t.short,
      cost: t.cost,
      role: t.role,
      traits: t.traits,
      image: t.image,
    },
  ])
);

export const SEASON12_EQUIPMENT = WIKI_EQUIPMENT.filter((e) => e.simulatable).map((e) => ({
  id: e.id,
  label: e.name_fr,
  tier: e.tier as "T1" | "T3",
  image: e.image,
}));

export const COMBAT_MODIFIERS = WIKI_MODIFIERS.filter((m) => m.simulatable).map((m) => ({
  id: m.id,
  label: m.name_fr,
  image: m.image,
}));

export interface LabPreset {
  id: string;
  label_fr: string;
  label_en: string;
  modifier: string;
  teamA: LabTeam;
  teamB: LabTeam;
}

export const LAB_PRESETS: LabPreset[] = [
  {
    id: "ranger_vs_tank",
    label_fr: "Ranger / Noble vs Méga Chevalier",
    label_en: "Ranger / Noble vs Mega Knight",
    modifier: "none",
    teamA: {
      units: [
        { name: "knight", star: 2, row: 0, col: 1 },
        { name: "valkyrie", star: 2, row: 0, col: 3 },
        { name: "dark_prince", star: 2, row: 1, col: 2 },
        { name: "musketeer", star: 3, row: 3, col: 0 },
        { name: "magic_archer", star: 2, row: 3, col: 4 },
        { name: "archer_queen", star: 2, row: 2, col: 2 },
      ],
      items: [["pekka_sword", 3]],
      ruler: "royale_king",
      rounds_lost: 1,
    },
    teamB: {
      units: [
        { name: "mega_knight", star: 2, row: 0, col: 2 },
        { name: "giant", star: 2, row: 0, col: 0 },
        { name: "pekka", star: 2, row: 1, col: 3 },
        { name: "princess", star: 2, row: 3, col: 4 },
        { name: "firecracker", star: 3, row: 3, col: 1 },
        { name: "bandit", star: 2, row: 1, col: 0 },
      ],
      items: [["maidens_shield", 0]],
      ruler: "barbarian_king",
      rounds_lost: 2,
    },
  },
  {
    id: "anti_assassin",
    label_fr: "Contre-Assassin (Voleuse + Gobelin)",
    label_en: "Anti-Assassin (Bandit + Goblin)",
    modifier: "ultimo_esfuerzo",
    teamA: {
      units: [
        { name: "boss_bandit", star: 2, row: 0, col: 2 },
        { name: "knight", star: 3, row: 0, col: 1 },
        { name: "golden_knight", star: 2, row: 1, col: 3 },
        { name: "musketeer", star: 3, row: 3, col: 4 },
        { name: "princess", star: 2, row: 3, col: 0 },
      ],
      items: [["archer_queens_cape", 3]],
      ruler: "royale_king",
      rounds_lost: 2,
    },
    teamB: {
      units: [
        { name: "barbarian", star: 3, row: 0, col: 2 },
        { name: "bandit", star: 3, row: 1, col: 0 },
        { name: "mini_pekka", star: 2, row: 1, col: 4 },
        { name: "goblin", star: 3, row: 0, col: 3 },
        { name: "dart_goblin", star: 2, row: 3, col: 2 },
      ],
      items: [["pekka_sword", 1]],
      ruler: "goblin_queen",
      rounds_lost: 1,
    },
  },
  {
    id: "goblin_econ",
    label_fr: "Gobelin 4 + Forêt vs As / Revenant",
    label_en: "Goblin 4 + Forest vs Ace / Undead",
    modifier: "bebida_monstruosa",
    teamA: {
      units: [
        { name: "goblin_machine", star: 2, row: 0, col: 2 },
        { name: "goblin", star: 3, row: 0, col: 1 },
        { name: "bandit", star: 2, row: 1, col: 3 },
        { name: "dart_goblin", star: 3, row: 3, col: 0 },
        { name: "firecracker", star: 3, row: 3, col: 4 },
        { name: "spear_goblin", star: 2, row: 2, col: 1 },
      ],
      items: [["duchess_dagger", 3]],
      ruler: "spirit_empress",
      rounds_lost: 0,
    },
    teamB: {
      units: [
        { name: "skeleton_king", star: 2, row: 0, col: 2 },
        { name: "giant_skeleton", star: 2, row: 0, col: 0 },
        { name: "pekka", star: 3, row: 1, col: 3 },
        { name: "witch", star: 2, row: 3, col: 2 },
        { name: "executioner", star: 2, row: 3, col: 4 },
        { name: "bomber", star: 3, row: 2, col: 0 },
      ],
      items: [["legendary_shield", 0]],
      ruler: "elixir_loong",
      rounds_lost: 1,
    },
  },
];

export function computeActiveSynergies(
  units: LabUnit[]
): Array<{ trait: string; count: number; tier: number }> {
  const distinct = Array.from(new Set(units.map((u) => u.name)));
  const counts: Record<string, number> = {};
  for (const nm of distinct) {
    const meta = WIKI_TROOP_MAP[nm];
    if (!meta) continue;
    for (const tr of meta.traits) {
      counts[tr] = (counts[tr] || 0) + 1;
    }
  }
  return Object.entries(counts)
    .map(([trait, count]) => ({
      trait,
      count,
      tier: count >= 6 ? 6 : count >= 4 ? 4 : count >= 2 ? 2 : 0,
    }))
    .filter((x) => x.count > 0)
    .sort((a, b) => b.tier - a.tier || b.count - a.count || a.trait.localeCompare(b.trait));
}
