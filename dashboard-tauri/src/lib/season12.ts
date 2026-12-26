import rawCatalog from "../data/wikiCatalog.json";
import type { AppLanguage, LabTeam, LabUnit } from "./types";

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
export const WIKI_TROOPS: WikiTroop[] = WIKI_CATALOG.troops;
export const WIKI_EQUIPMENT: WikiEquipment[] = WIKI_CATALOG.equipment;
export const WIKI_TRAITS: WikiTrait[] = WIKI_CATALOG.traits;
export const WIKI_MODIFIERS: WikiModifier[] = WIKI_CATALOG.modifiers;
export const WIKI_RULERS: WikiRuler[] = WIKI_CATALOG.rulers;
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
