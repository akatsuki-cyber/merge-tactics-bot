import type { RulerId } from "./types";

export interface RulerMeta {
  id: RulerId;
  name: string;
  maturity: "calibrated" | "beta" | "experimental" | "generic";
  badge: string;
  summary: string;
}

export const RULER_CATALOG: RulerMeta[] = [
  {
    id: "royale_king",
    name: "Royale King",
    maturity: "calibrated",
    badge: "Calibré ✓",
    summary: "Ouverture contrôlée R1 puis pivot massif R2+ (Royal Commission + Quêtes).",
  },
  {
    id: "spirit_empress",
    name: "Spirit Empress",
    maturity: "beta",
    badge: "Bêta",
    summary: "Fusion Foresight (+1 élixir/fusion) — favorise le cyclage shop actif.",
  },
  {
    id: "barbarian_king",
    name: "Barbarian King",
    maturity: "beta",
    badge: "Bêta",
    summary: "Tempo équilibré dès le Round 1 avec réserve d'élixir maîtrisée.",
  },
  {
    id: "elixir_loong",
    name: "Elixir Loong",
    maturity: "beta",
    badge: "Bêta",
    summary: "+1 slot d'équipe (cap 7) & +1 élixir/round — jeu en série de victoires.",
  },
  {
    id: "goblin_queen",
    name: "Goblin Queen",
    maturity: "beta",
    badge: "Bêta",
    summary: "Copies Gobelins bonus sur KO — tempo fusions rapide et cyclage actif.",
  },
  {
    id: "dagger_duchess",
    name: "Dagger Duchess",
    maturity: "experimental",
    badge: "Exp.",
    summary: "Tempo très agressif dès le Round 1 sans réserve d'élixir.",
  },
  {
    id: "standard",
    name: "Standard",
    maturity: "generic",
    badge: "Générique",
    summary: "Profil polyvalent compatible avec n'importe quel Ruler.",
  },
];

export function getRulerMeta(id: string): RulerMeta {
  return RULER_CATALOG.find((r) => r.id === id) ?? RULER_CATALOG[0];
}
