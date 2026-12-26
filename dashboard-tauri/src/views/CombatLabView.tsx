import { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Swords,
  Sparkles,
  ArrowUpDown,
  Trash2,
  RotateCcw,
  ChevronDown,
  ChevronRight,
  CheckCircle2,
  Zap,
  History,
  ArrowRight,
  Plus,
} from "lucide-react";
import type {
  AppLanguage,
  CombatLabResult,
  LabTeam,
  LabUnit,
  LostRoundAnalysis,
  PlacementOptimizeResult,
} from "../lib/types";
import {
  LAB_PRESETS,
  WIKI_EQUIP_MAP,
  WIKI_TRAIT_MAP,
  WIKI_TROOP_MAP,
  computeActiveSynergies,
  localizeModifierName,
  localizedWikiName,
} from "../lib/season12";
import {
  apiAnalyzeLabRound,
  apiOptimizePlacementLab,
  apiSimulateCombatLab,
} from "../lib/tauri";
import { SPRING_FLUID } from "../lib/motion";
import { Button, Card, SegmentedControl } from "../components/ui/Primitives";
import {
  HexArenaBoard,
  type ArenaSide,
  type ArenaSlot,
} from "../components/HexArenaBoard";
import {
  EquipmentVisualPicker,
  ModifierVisualPicker,
  SeasonFilterBar,
  TroopVisualPicker,
  type SeasonFilterValue,
} from "../components/VisualAssetPickers";

export interface CombatLabSeed {
  teamA: LabTeam;
  teamB: LabTeam;
  modifier: string;
  label?: string;
}

interface CombatLabViewProps {
  language: AppLanguage;
  externalSeed?: CombatLabSeed | null;
  onConsumeExternalSeed?: () => void;
  onNotify: (tone: "ok" | "info" | "error", text: string) => void;
}

type PickerTab = "troops" | "equipment";

function buildHumanVerdict(
  res: CombatLabResult,
  lang: AppLanguage
): {
  badge: string;
  badgeCls: string;
  headlineColor: string;
  sentence: string;
} {
  const pct = Math.round(res.win_rate_a * 100);
  const outOf10 = Math.max(0, Math.min(10, Math.round(res.win_rate_a * 10)));
  const avgDmgOut = Math.max(1, Math.round(res.avg_damage_to_b));
  const avgDmgIn = Math.max(1, Math.round(res.avg_damage_to_a));

  if (pct >= 62) {
    return {
      badge: lang === "fr" ? "Victoire probable" : "Likely Win",
      badgeCls: "border-statusOk/45 bg-statusOk/15 text-statusOk",
      headlineColor: "text-statusOk",
      sentence:
        lang === "fr"
          ? `Tu gagnes environ ${outOf10} combats sur 10 et tu infliges ~${avgDmgOut} PV en moyenne.`
          : `You win about ${outOf10} out of 10 fights, dealing ~${avgDmgOut} HP on average.`,
    };
  }
  if (pct >= 45) {
    return {
      badge: lang === "fr" ? "Combat serré" : "Close Fight",
      badgeCls: "border-accent/45 bg-accent/15 text-accent",
      headlineColor: "text-accent",
      sentence:
        lang === "fr"
          ? `Duel très équilibré (${outOf10}/10 victoires). Optimiser ton placement peut faire basculer le combat.`
          : `Very close matchup (${outOf10}/10 wins). Optimizing your hex layout can swing the outcome.`,
    };
  }
  return {
    badge: lang === "fr" ? "Défaite probable" : "Likely Loss",
    badgeCls: "border-statusErr/45 bg-statusErr/15 text-statusErr",
    headlineColor: "text-statusErr",
    sentence:
      lang === "fr"
        ? `Attention : tu perds environ ${10 - outOf10} combats sur 10 (-${avgDmgIn} PV en moyenne). Essaie d'optimiser ton placement.`
        : `Heads up: you lose about ${10 - outOf10} out of 10 fights (-${avgDmgIn} HP avg). Try optimizing placement.`,
  };
}

export function CombatLabView({
  language,
  externalSeed,
  onConsumeExternalSeed,
  onNotify,
}: CombatLabViewProps) {
  const [teamA, setTeamA] = useState<LabTeam>(() => LAB_PRESETS[0].teamA);
  const [teamB, setTeamB] = useState<LabTeam>(() => LAB_PRESETS[0].teamB);
  const [presetId, setPresetId] = useState<string>(() => LAB_PRESETS[0].id);
  const [modifier, setModifier] = useState<string>(() => LAB_PRESETS[0].modifier);
  const [seasonFilter, setSeasonFilter] = useState<SeasonFilterValue>(12);
  const [trials, setTrials] = useState<number>(200);

  const [selected, setSelected] = useState<ArenaSlot | null>({
    side: "A",
    row: 3,
    col: 0,
  });
  const [pickerTab, setPickerTab] = useState<PickerTab>("troops");
  const [addTroopId, setAddTroopId] = useState<string>("musketeer");
  const [addStar, setAddStar] = useState<number>(2);

  const [simResult, setSimResult] = useState<CombatLabResult | null>(null);
  const [optResult, setOptResult] = useState<PlacementOptimizeResult | null>(null);
  const [prevUnitsBeforeOpt, setPrevUnitsBeforeOpt] = useState<LabUnit[] | null>(null);
  const [showTechDetails, setShowTechDetails] = useState<boolean>(false);
  const [optBusy, setOptBusy] = useState<boolean>(false);
  const [lostBusy, setLostBusy] = useState<boolean>(false);
  const [lostAnalysis, setLostAnalysis] = useState<LostRoundAnalysis | null>(null);

  // Import round directly from Autopsy What-If
  useEffect(() => {
    if (!externalSeed) return;
    setTeamA(externalSeed.teamA);
    setTeamB(externalSeed.teamB);
    setPresetId("custom");
    setModifier(externalSeed.modifier || "none");
    setOptResult(null);
    setPrevUnitsBeforeOpt(null);
    setSelected(
      externalSeed.teamA.units[0]
        ? {
            side: "A",
            row: externalSeed.teamA.units[0].row,
            col: externalSeed.teamA.units[0].col,
          }
        : null
    );
    onConsumeExternalSeed?.();
  }, [externalSeed, onConsumeExternalSeed]);

  const runSimulation = useCallback(
    async (a: LabTeam, b: LabTeam, mod: string, n: number) => {
      if (a.units.length === 0 || b.units.length === 0) {
        setSimResult(null);
        return;
      }
      try {
        const res = await apiSimulateCombatLab({
          team_a: a,
          team_b: b,
          modifier: mod,
          trials: n,
          base_seed: 1001,
        });
        setSimResult(res);
      } catch (e) {
        onNotify("error", String(e));
      }
    },
    [onNotify]
  );

  // Seamless instant simulation on every layout / star / equipment / modifier change
  useEffect(() => {
    const id = window.setTimeout(() => {
      void runSimulation(teamA, teamB, modifier, trials);
    }, 75);
    return () => window.clearTimeout(id);
  }, [teamA, teamB, modifier, trials, runSimulation]);

  const getTeam = (side: ArenaSide) => (side === "A" ? teamA : teamB);
  const updateTeam = (side: ArenaSide, updater: (prev: LabTeam) => LabTeam) => {
    setOptResult(null);
    setPrevUnitsBeforeOpt(null);
    setPresetId("custom");
    if (side === "A") setTeamA(updater);
    else setTeamB(updater);
  };

  const findUnitIdx = (team: LabTeam, row: number, col: number) =>
    team.units.findIndex((u) => u.row === row && u.col === col);

  const handleMoveUnit = (
    side: ArenaSide,
    fromRow: number,
    fromCol: number,
    toRow: number,
    toCol: number
  ) => {
    updateTeam(side, (prev) => {
      const srcIdx = findUnitIdx(prev, fromRow, fromCol);
      if (srcIdx === -1) return prev;
      const dstIdx = findUnitIdx(prev, toRow, toCol);
      const next = prev.units.map((u) => ({ ...u }));
      if (dstIdx !== -1) {
        next[srcIdx].row = toRow;
        next[srcIdx].col = toCol;
        next[dstIdx].row = fromRow;
        next[dstIdx].col = fromCol;
      } else {
        next[srcIdx].row = toRow;
        next[srcIdx].col = toCol;
      }
      return { ...prev, units: next };
    });
    setSelected({ side, row: toRow, col: toCol });
  };

  const handleHexClick = (side: ArenaSide, row: number, col: number) => {
    const team = getTeam(side);
    const hitIdx = findUnitIdx(team, row, col);

    // Left-click an occupied unit -> select it for inspection (stars, equipment, replace).
    // Drag-and-drop handles moving & swapping cleanly!
    if (hitIdx !== -1) {
      setSelected({ side, row, col });
      return;
    }

    // Left-click an EMPTY (+) hex -> select that exact slot in "Add card here" mode
    // and switch right-hand palette straight to Troops so clicking any card places it here!
    if (team.units.length >= 8) {
      onNotify(
        "info",
        language === "fr"
          ? "Maximum 8 unités par côté (7 troupes + Mannequin)."
          : "Maximum 8 units per side (7 troops + Dummy)."
      );
      return;
    }
    setSelected({ side, row, col });
    setPickerTab("troops");
  };

  const handleRemoveUnit = (side: ArenaSide, row: number, col: number) => {
    const team = getTeam(side);
    const rmIdx = findUnitIdx(team, row, col);
    if (rmIdx === -1) return;
    updateTeam(side, (prev) => {
      const nextUnits = prev.units.filter((_, i) => i !== rmIdx);
      const nextItems: Array<[string, number]> = prev.items
        .filter(([, uIdx]) => uIdx !== rmIdx)
        .map(([eq, uIdx]) => [eq, uIdx > rmIdx ? uIdx - 1 : uIdx]);
      return { ...prev, units: nextUnits, items: nextItems };
    });
    if (selected?.side === side && selected.row === row && selected.col === col) {
      setSelected(null);
    }
  };

  const handleDropTroop = (side: ArenaSide, row: number, col: number, troopId: string) => {
    setAddTroopId(troopId);
    const team = getTeam(side);
    const hitIdx = findUnitIdx(team, row, col);
    if (hitIdx !== -1) {
      updateTeam(side, (prev) => ({
        ...prev,
        units: prev.units.map((u, i) => (i === hitIdx ? { ...u, name: troopId } : u)),
      }));
      setSelected({ side, row, col });
      return;
    }
    if (team.units.length >= 8) {
      onNotify(
        "info",
        language === "fr"
          ? "Maximum 8 unités par côté (7 troupes + Mannequin)."
          : "Maximum 8 units per side (7 troops + Dummy)."
      );
      return;
    }
    updateTeam(side, (prev) => ({
      ...prev,
      units: [...prev.units, { name: troopId, star: addStar, row, col }],
    }));
    setSelected({ side, row, col });
  };

  const handleDropEquipment = (side: ArenaSide, row: number, col: number, itemId: string) => {
    const team = getTeam(side);
    const hitIdx = findUnitIdx(team, row, col);
    if (hitIdx === -1) return;
    updateTeam(side, (prev) => {
      const filtered = prev.items.filter(([, uIdx]) => uIdx !== hitIdx);
      const nextItems: Array<[string, number]> = itemId
        ? [...filtered, [itemId, hitIdx]]
        : filtered;
      return { ...prev, items: nextItems };
    });
    setSelected({ side, row, col });
  };

  const selectedUnitInfo = useMemo(() => {
    if (!selected) return null;
    const team = selected.side === "A" ? teamA : teamB;
    const idx = findUnitIdx(team, selected.row, selected.col);
    if (idx === -1) return null;
    const itemEntry = team.items.find(([, uIdx]) => uIdx === idx);
    const teamSyns = new Map(
      computeActiveSynergies(team.units).map((s) => [s.trait, s])
    );
    return {
      side: selected.side,
      idx,
      unit: team.units[idx],
      troopMeta: WIKI_TROOP_MAP[team.units[idx].name],
      itemId: itemEntry ? itemEntry[0] : "",
      itemMeta: itemEntry ? WIKI_EQUIP_MAP[itemEntry[0]] : undefined,
      teamSyns,
    };
  }, [selected, teamA, teamB]);

  const handlePickTroop = (troopId: string) => {
    setAddTroopId(troopId);
    if (selectedUnitInfo) {
      updateTeam(selectedUnitInfo.side, (prev) => ({
        ...prev,
        units: prev.units.map((u, i) =>
          i === selectedUnitInfo.idx ? { ...u, name: troopId } : u
        ),
      }));
      return;
    }
    if (selected) {
      // An empty (+) hex is selected -> place the clicked troop directly into it!
      const team = getTeam(selected.side);
      if (team.units.length >= 8) {
        onNotify(
          "info",
          language === "fr"
            ? "Maximum 8 unités par côté (7 troupes + Mannequin)."
            : "Maximum 8 units per side (7 troops + Dummy)."
        );
        return;
      }
      updateTeam(selected.side, (prev) => ({
        ...prev,
        units: [
          ...prev.units,
          { name: troopId, star: addStar, row: selected.row, col: selected.col },
        ],
      }));
    }
  };

  const handleSetStar = (star: number) => {
    setAddStar(star);
    if (selectedUnitInfo) {
      updateTeam(selectedUnitInfo.side, (prev) => ({
        ...prev,
        units: prev.units.map((u, i) =>
          i === selectedUnitInfo.idx ? { ...u, star } : u
        ),
      }));
    }
  };

  const handleSetEquipment = (itemId: string) => {
    if (!selectedUnitInfo) return;
    updateTeam(selectedUnitInfo.side, (prev) => {
      const filtered = prev.items.filter(([, uIdx]) => uIdx !== selectedUnitInfo.idx);
      const nextItems: Array<[string, number]> = itemId
        ? [...filtered, [itemId, selectedUnitInfo.idx]]
        : filtered;
      return { ...prev, items: nextItems };
    });
  };

  const handleRemoveSelected = () => {
    if (!selectedUnitInfo) return;
    const rmIdx = selectedUnitInfo.idx;
    updateTeam(selectedUnitInfo.side, (prev) => {
      const nextUnits = prev.units.filter((_, i) => i !== rmIdx);
      const nextItems: Array<[string, number]> = prev.items
        .filter(([, uIdx]) => uIdx !== rmIdx)
        .map(([eq, uIdx]) => [eq, uIdx > rmIdx ? uIdx - 1 : uIdx]);
      return { ...prev, units: nextUnits, items: nextItems };
    });
    setSelected(null);
  };

  const handleOptimize = async () => {
    setOptBusy(true);
    try {
      const snapshot = teamA.units.map((u) => ({ ...u }));
      const res = await apiOptimizePlacementLab({
        team_a: teamA,
        team_b: teamB,
        modifier,
        trials: 32,
        base_seed: 2026,
      });
      setPrevUnitsBeforeOpt(snapshot);
      setOptResult(res);
      setTeamA((prev) => ({ ...prev, units: res.best_units }));
      onNotify("ok", res.summary);
    } catch (e) {
      onNotify("error", String(e));
    } finally {
      setOptBusy(false);
    }
  };

  const handleUndoOptimize = () => {
    if (!prevUnitsBeforeOpt) return;
    setTeamA((prev) => ({ ...prev, units: prevUnitsBeforeOpt }));
    setPrevUnitsBeforeOpt(null);
    setOptResult(null);
  };

  const handleSwapSides = () => {
    const prevA = teamA;
    setTeamA(teamB);
    setTeamB(prevA);
    setPresetId("custom");
    setSelected(null);
    setOptResult(null);
    setPrevUnitsBeforeOpt(null);
  };

  const normalizeEquipId = (raw: string): string => {
    const map: Record<string, string> = {
      equipment_sword: "pekka_sword",
      equipment_shield: "maidens_shield",
      equipment_lance: "princes_lance",
      equipment_axe: "valkyries_axe",
      equipment_harpoon: "fishermans_hook",
      equipment_potion: "lumberjacks_jar",
      equipment_wings: "battle_healers_blessing",
      equipment_cloak: "archer_queens_cape",
      legendary_equipment_shield: "legendary_shield",
      legendary_equipment_lance: "legendary_lance",
      legendary_equipment_axe: "legendary_axe",
      legendary_equipment_dagger: "duchess_dagger",
    };
    return map[raw] || raw;
  };

  const toLabTeam = (raw: LabTeam): LabTeam => ({
    units: (raw.units || []).map((u) => ({
      name: u.name,
      star: Math.max(1, Math.min(4, Number(u.star) || 1)),
      row: Math.max(0, Math.min(3, Number(u.row) || 0)),
      col: Math.max(0, Math.min(4, Number(u.col) || 0)),
    })),
    items: (raw.items || [])
      .filter((it): it is [string, number] => Array.isArray(it) && it.length >= 2)
      .map(([eq, idx]) => [normalizeEquipId(String(eq)), Number(idx)]),
    ruler: raw.ruler || "royale_king",
    rounds_lost: Number(raw.rounds_lost || 0),
    undead_kos: Number(raw.undead_kos || 0),
    num_dummies: Number(raw.num_dummies || 0),
  });

  const handleLoadLastLoss = async () => {
    setLostBusy(true);
    try {
      const res = await apiAnalyzeLabRound(undefined, undefined, 100);
      if (!res.ok || !res.actual?.spec || !res.enemy_spec) {
        onNotify(
          "error",
          res.error ||
            (language === "fr"
              ? "Aucune manche perdue avec adversaire enregistrée."
              : "No recorded lost round with enemy board found.")
        );
        return;
      }
      const actualA = toLabTeam(res.actual.spec);
      const enemyB = toLabTeam(res.enemy_spec);
      setLostAnalysis(res);
      setTeamA(actualA);
      setTeamB(enemyB);
      setModifier(res.round_info?.modifier || "none");
      setPresetId("custom");
      setOptResult(null);
      setPrevUnitsBeforeOpt(null);
      setSelected(
        actualA.units[0]
          ? { side: "A", row: actualA.units[0].row, col: actualA.units[0].col }
          : null
      );
      const localizedMod = localizeModifierName(
        res.round_info?.modifier,
        language,
        res.round_info?.modifier_label
      );
      onNotify(
        "ok",
        language === "fr"
          ? `Dernière défaite chargée · Round ${res.round_info?.round ?? "?"} · ${localizedMod}`
          : `Last lost round loaded · Round ${res.round_info?.round ?? "?"} · ${localizedMod}`
      );
    } catch (e) {
      onNotify("error", String(e));
    } finally {
      setLostBusy(false);
    }
  };

  const handleApplyLostOptimal = () => {
    if (!lostAnalysis?.optimal?.spec || !lostAnalysis?.actual?.spec) return;
    setPrevUnitsBeforeOpt(teamA.units.map((u) => ({ ...u })));
    setTeamA(toLabTeam(lostAnalysis.optimal.spec));
  };

  const handleRestoreLostActual = () => {
    if (!lostAnalysis?.actual?.spec) return;
    setTeamA(toLabTeam(lostAnalysis.actual.spec));
    setPrevUnitsBeforeOpt(null);
    setOptResult(null);
  };

  const applyPreset = (nextPresetId: string) => {
    const p = LAB_PRESETS.find((x) => x.id === nextPresetId);
    if (!p) return;
    setLostAnalysis(null);
    setPresetId(p.id);
    setTeamA(p.teamA);
    setTeamB(p.teamB);
    setModifier(p.modifier);
    setSelected(
      p.teamA.units[0]
        ? { side: "A", row: p.teamA.units[0].row, col: p.teamA.units[0].col }
        : null
    );
    setOptResult(null);
    setPrevUnitsBeforeOpt(null);
  };

  const wrPct = simResult ? Math.round(simResult.win_rate_a * 100) : 50;
  const verdict = simResult ? buildHumanVerdict(simResult, language) : null;
  const maxBin = simResult ? Math.max(1, ...simResult.dmg_bins) : 1;

  const activeAddTroop = WIKI_TROOP_MAP[addTroopId];

  return (
    <div className="mx-auto max-w-6xl space-y-2.5">
      {/* Compact Top Bar: Title + Preset + Visual Modifier Picker + Season Filter + Swap */}
      <Card className="p-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center gap-1.5 pr-1">
              <Swords className="h-4 w-4 text-accent" />
              <span className="text-sm font-semibold text-ink">
                {language === "fr" ? "Labo Combat 2D" : "2D Combat Lab"}
              </span>
            </div>

            <select
              aria-label="Preset"
              value={presetId}
              onChange={(e) => applyPreset(e.target.value)}
              className="h-8 rounded-inner border border-white/10 bg-canvas px-2 text-xs text-ink focus:border-accent focus:outline-none"
            >
              {presetId === "custom" && (
                <option value="custom" className="bg-surface text-ink">
                  {language === "fr" ? "Composition personnalisée" : "Custom Comp"}
                </option>
              )}
              {LAB_PRESETS.map((p) => (
                <option key={p.id} value={p.id} className="bg-surface text-ink">
                  {language === "fr" ? p.label_fr : p.label_en}
                </option>
              ))}
            </select>

            <Button
              variant="secondary"
              size="sm"
              loading={lostBusy}
              onClick={handleLoadLastLoss}
              title={
                language === "fr"
                  ? "Charger la dernière manche perdue (ton board + l'adversaire réel) pour trouver comment gagner"
                  : "Load your last lost round (your board + actual opponent) to find a winning placement"
              }
            >
              <History className="h-3.5 w-3.5 text-statusWarn" />
              {language === "fr" ? "Dernière défaite" : "Last Loss"}
            </Button>

            <ModifierVisualPicker
              selectedModId={modifier}
              season={seasonFilter}
              language={language}
              onSelectMod={(id) => {
                setModifier(id);
                setOptResult(null);
              }}
            />
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <SeasonFilterBar
              season={seasonFilter}
              language={language}
              onChange={setSeasonFilter}
            />
            <Button
              variant="ghost"
              size="sm"
              onClick={handleSwapSides}
              title={
                language === "fr"
                  ? "Inverser ton plateau et celui de l'adversaire"
                  : "Swap both teams"
              }
            >
              <ArrowUpDown className="h-3.5 w-3.5" />
              A ↔ B
            </Button>
          </div>
        </div>
      </Card>

      {/* Main 2-Column Workspace */}
      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12 items-start">
        {/* Left: Authentic Merge Tactics 8x5 Hex Arena with Real Portraits */}
        <Card className="p-3 lg:col-span-6">
          <HexArenaBoard
            teamA={teamA}
            teamB={teamB}
            selected={selected}
            language={language}
            onHexClick={handleHexClick}
            onMoveUnit={handleMoveUnit}
            onRemoveUnit={handleRemoveUnit}
            onDropTroop={handleDropTroop}
            onDropEquipment={handleDropEquipment}
            onChangeRuler={(side, rid) =>
              updateTeam(side, (prev) => ({ ...prev, ruler: rid }))
            }
          />
        </Card>

        {/* Right: Human-Friendly Verdict + Visual Card / Equipment Picker */}
        <div className="lg:col-span-6 space-y-2.5">
          {/* 1. Clean Human-Friendly Prediction Card */}
          <Card className="p-4 space-y-3">
            {simResult && verdict ? (
              <>
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-baseline gap-2.5">
                    <span className={`text-3xl font-bold tabular-nums ${verdict.headlineColor}`}>
                      {wrPct}%
                    </span>
                    <span className="text-xs text-inkMuted">
                      {language === "fr" ? "de chances de gagner" : "chance to win"}
                    </span>
                  </div>
                  <span
                    className={`rounded-full border px-2.5 py-0.5 text-xs font-semibold ${verdict.badgeCls}`}
                  >
                    {verdict.badge}
                  </span>
                </div>

                {/* Simple 2-Side Tug-of-War Bar */}
                <div className="space-y-1">
                  <div className="h-2.5 w-full overflow-hidden rounded-full bg-statusErr/30">
                    <motion.div
                      initial={false}
                      animate={{ width: `${Math.max(4, Math.min(96, wrPct))}%` }}
                      transition={SPRING_FLUID}
                      className={`h-full rounded-full ${
                        wrPct >= 62
                          ? "bg-statusOk"
                          : wrPct >= 45
                          ? "bg-accent"
                          : "bg-statusErr"
                      }`}
                    />
                  </div>
                  <div className="flex justify-between text-[10px] font-medium text-inkMuted">
                    <span>
                      {language === "fr" ? "Toi" : "You"} ({wrPct}%)
                    </span>
                    <span>
                      {language === "fr" ? "Adversaire" : "Opponent"} ({100 - wrPct}%)
                    </span>
                  </div>
                </div>

                {/* Plain Human Sentence */}
                <p className="text-xs leading-relaxed text-ink">{verdict.sentence}</p>

                {/* Lost-Round Replay Recommendations Strip (when "Dernière défaite" is loaded) */}
                {lostAnalysis && lostAnalysis.round_info && (
                  <div className="rounded-inner border border-statusWarn/35 bg-statusWarn/[0.07] p-2.5 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold text-statusWarn">
                        <History className="h-3.5 w-3.5" />
                        {(() => {
                          const modName = localizeModifierName(
                            lostAnalysis.round_info.modifier,
                            language,
                            lostAnalysis.round_info.modifier_label
                          );
                          return language === "fr"
                            ? `Dernière défaite · Round ${lostAnalysis.round_info.round} · ${modName}`
                            : `Last Loss · Round ${lostAnalysis.round_info.round} · ${modName}`;
                        })()}
                      </span>
                      <div className="flex items-center gap-1.5">
                        <Button variant="secondary" size="sm" onClick={handleRestoreLostActual}>
                          {language === "fr" ? "Réel" : "Actual"}
                        </Button>
                        <Button variant="primary" size="sm" onClick={handleApplyLostOptimal}>
                          <Sparkles className="h-3 w-3" />
                          {language === "fr" ? "Contre-placement IA" : "AI Counter"}
                        </Button>
                      </div>
                    </div>
                    {lostAnalysis.recommendations && lostAnalysis.recommendations.length > 0 && (
                      <ul className="space-y-1 text-[11px] text-ink">
                        {lostAnalysis.recommendations.slice(0, 3).map((rec, i) => (
                          <li key={i} className="flex items-start gap-1.5">
                            <ArrowRight className="mt-0.5 h-3 w-3 shrink-0 text-accent" />
                            <span>{rec}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}

                {/* Primary Hero CTA: Optimize Placement */}
                <div className="flex flex-wrap items-center gap-2">
                  <Button
                    variant="primary"
                    size="md"
                    loading={optBusy}
                    disabled={teamA.units.length === 0 || teamB.units.length === 0}
                    onClick={handleOptimize}
                    className="flex-1"
                  >
                    <Sparkles className="h-4 w-4" />
                    {language === "fr"
                      ? "Optimiser mon placement"
                      : "Optimize my placement"}
                  </Button>
                  {prevUnitsBeforeOpt && (
                    <Button variant="secondary" size="md" onClick={handleUndoOptimize}>
                      <RotateCcw className="h-3.5 w-3.5" />
                      {language === "fr" ? "Annuler" : "Undo"}
                    </Button>
                  )}
                </div>

                {optResult && (
                  <div className="flex items-center gap-2 rounded-inner border border-statusOk/35 bg-statusOk/10 px-3 py-1.5 text-xs text-statusOk">
                    <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
                    <span>
                      {optResult.delta_win_rate > 0.005
                        ? language === "fr"
                          ? `Gain trouvé : +${(optResult.delta_win_rate * 100).toFixed(1)}% de chances de victoire (${(optResult.baseline_win_rate * 100).toFixed(0)}% → ${(optResult.best_win_rate * 100).toFixed(0)}%)`
                          : `Improved: +${(optResult.delta_win_rate * 100).toFixed(1)}% win chance (${(optResult.baseline_win_rate * 100).toFixed(0)}% → ${(optResult.best_win_rate * 100).toFixed(0)}%)`
                        : language === "fr"
                        ? "Ton placement actuel est déjà le meilleur testé."
                        : "Your current layout is already optimal."}
                    </span>
                  </div>
                )}

                {/* Collapsible Advanced Technical Details (closed by default for simplicity) */}
                <div className="border-t border-white/[0.06] pt-2">
                  <button
                    type="button"
                    onClick={() => setShowTechDetails((v) => !v)}
                    className="flex w-full items-center justify-between text-[11px] font-medium text-inkMuted hover:text-ink"
                  >
                    <span className="inline-flex items-center gap-1">
                      {showTechDetails ? (
                        <ChevronDown className="h-3.5 w-3.5" />
                      ) : (
                        <ChevronRight className="h-3.5 w-3.5" />
                      )}
                      {language === "fr" ? "Détails techniques" : "Technical details"}
                    </span>
                    <span className="inline-flex items-center gap-1 font-mono text-[10px]">
                      <Zap className="h-3 w-3 text-accent" />
                      {simResult.trials} duels · {simResult.elapsed_ms.toFixed(1)} ms
                    </span>
                  </button>

                  <AnimatePresence initial={false}>
                    {showTechDetails && (
                      <motion.div
                        key="tech-details"
                        initial={{ opacity: 0, height: 0 }}
                        animate={{ opacity: 1, height: "auto" }}
                        exit={{ opacity: 0, height: 0 }}
                        transition={SPRING_FLUID}
                        className="overflow-hidden"
                      >
                        <div className="mt-2.5 space-y-2 text-[11px]">
                          <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[10px] text-inkMuted">
                            <span>
                              {simResult.wins_a}V · {simResult.draws}N · {simResult.wins_b}D
                            </span>
                            <span>
                              Delta PV :{" "}
                              {simResult.avg_hp_delta >= 0 ? "+" : ""}
                              {simResult.avg_hp_delta.toFixed(2)} · ~
                              {simResult.avg_duration_s.toFixed(1)}s
                              {simResult.avg_goblin_elixir_a > 0
                                ? ` · +${simResult.avg_goblin_elixir_a.toFixed(1)}⚡ Gob`
                                : ""}
                            </span>
                            <select
                              aria-label="Nombre de combats"
                              value={trials}
                              onChange={(e) => setTrials(Number(e.target.value))}
                              className="h-6 rounded border border-white/10 bg-canvas px-1.5 text-[10px] text-ink"
                            >
                              <option value={100}>100</option>
                              <option value={200}>200</option>
                              <option value={500}>500</option>
                            </select>
                          </div>

                          <div className="flex h-12 items-end gap-0.5 rounded-lg border border-white/[0.06] bg-canvas/70 px-1.5 pt-1.5 pb-1">
                            {simResult.dmg_bins.map((count, i) => {
                              const signed = i - 7;
                              const hPct = Math.round((count / maxBin) * 100);
                              const barCls =
                                signed > 0
                                  ? "bg-statusOk/75"
                                  : signed < 0
                                  ? "bg-statusErr/75"
                                  : "bg-inkMuted/60";
                              return (
                                <div
                                  key={i}
                                  title={`Delta PV ${signed >= 0 ? `+${signed}` : signed}: ${count}`}
                                  className="flex h-full flex-1 flex-col items-center justify-end"
                                >
                                  <div
                                    className={`w-full rounded-t ${barCls}`}
                                    style={{
                                      height: `${Math.max(count > 0 ? 10 : 2, hPct)}%`,
                                    }}
                                  />
                                </div>
                              );
                            })}
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>
              </>
            ) : (
              <div className="py-4 text-center text-xs text-inkMuted">
                {language === "fr"
                  ? "Place au moins une troupe de chaque côté pour voir la prédiction."
                  : "Place at least one troop on each side to predict the fight."}
              </div>
            )}
          </Card>

          {/* 2. Visual Unit Inspector + Card & Equipment Visual Grids */}
          <Card className="p-3.5 space-y-3">
            {/* Selected Unit Header OR Empty-Hex Placement Header */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-2.5">
              {selectedUnitInfo ? (
                <div className="flex items-center gap-2.5 min-w-0">
                  <div className="relative h-10 w-10 shrink-0 overflow-hidden rounded-lg border border-accent/50 bg-canvas">
                    {selectedUnitInfo.troopMeta?.image && (
                      <img
                        src={selectedUnitInfo.troopMeta.image}
                        alt=""
                        decoding="sync"
                        className="h-full w-full object-cover"
                      />
                    )}
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-xs font-bold text-ink truncate">
                        {localizedWikiName(
                          selectedUnitInfo.troopMeta,
                          language,
                          selectedUnitInfo.unit.name
                        )}
                      </span>
                      <span className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[10px] text-inkMuted">
                        {selectedUnitInfo.side === "A"
                          ? language === "fr"
                            ? "Ton camp"
                            : "Yours"
                          : language === "fr"
                          ? "Adversaire"
                          : "Enemy"}
                      </span>
                    </div>
                    <div className="mt-0.5 flex flex-wrap items-center gap-1.5 text-[10px] text-inkMuted">
                      {(selectedUnitInfo.troopMeta?.traits ?? []).map((tid) => {
                        const tr = WIKI_TRAIT_MAP[tid];
                        const trLabel = localizedWikiName(tr, language, tid);
                        const stat = selectedUnitInfo.teamSyns.get(tid);
                        const cnt = stat?.count ?? 0;
                        const tier = stat?.tier ?? 0;
                        const pillCls =
                          tier >= 6
                            ? "border-gold/55 bg-gold/15 text-gold"
                            : tier >= 4
                            ? "border-accent/55 bg-accent/15 text-accent"
                            : tier >= 2
                            ? "border-statusOk/45 bg-statusOk/15 text-statusOk"
                            : "border-white/10 bg-canvas text-inkMuted";
                        return (
                          <span
                            key={`sel-tr-${tid}`}
                            title={`${trLabel} (${cnt})`}
                            className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-[1px] font-medium ${pillCls}`}
                          >
                            {tr?.image && (
                              <img
                                src={tr.image}
                                alt=""
                                decoding="sync"
                                className="h-3.5 w-3.5 object-contain"
                              />
                            )}
                            <span className="font-mono text-[10px] font-bold tabular-nums">
                              {cnt}
                            </span>
                          </span>
                        );
                      })}
                      {selectedUnitInfo.itemMeta && (
                        <span
                          title={localizedWikiName(
                            selectedUnitInfo.itemMeta,
                            language,
                            selectedUnitInfo.itemId
                          )}
                          className="inline-flex items-center gap-1 rounded-full border border-gold/45 bg-gold/15 px-1.5 py-[1px]"
                        >
                          <img
                            src={selectedUnitInfo.itemMeta.image}
                            alt=""
                            decoding="sync"
                            className="h-3.5 w-3.5 object-contain"
                          />
                        </span>
                      )}
                    </div>
                  </div>
                </div>
              ) : selected ? (
                <div className="flex items-center gap-2.5 min-w-0">
                  <div
                    className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-lg border-2 ${
                      selected.side === "A"
                        ? "border-accent/65 bg-accent/15 text-accent"
                        : "border-statusErr/65 bg-statusErr/15 text-statusErr"
                    }`}
                  >
                    <Plus className="h-5 w-5 stroke-[2.5]" />
                  </div>
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5 text-xs font-bold text-ink truncate">
                      <span>
                        {language === "fr" ? "Ajouter une troupe" : "Add a troop"}
                      </span>
                      <span
                        className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                          selected.side === "A"
                            ? "bg-accent/15 text-accent"
                            : "bg-statusErr/15 text-statusErr"
                        }`}
                      >
                        {selected.side === "A"
                          ? language === "fr"
                            ? "Ton camp"
                            : "Yours"
                          : language === "fr"
                          ? "Adversaire"
                          : "Enemy"}
                      </span>
                    </div>
                    <div className="text-[10px] text-inkMuted">
                      {language === "fr"
                        ? "Clique une carte ci-dessous pour la poser dans cet hexagone"
                        : "Click any card below to place it in this hex"}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="flex items-center gap-2.5 min-w-0">
                  <div className="h-10 w-10 shrink-0 overflow-hidden rounded-lg border border-white/15 bg-canvas">
                    {activeAddTroop?.image && (
                      <img
                        src={activeAddTroop.image}
                        alt=""
                        decoding="sync"
                        className="h-full w-full object-cover"
                      />
                    )}
                  </div>
                  <div className="min-w-0">
                    <div className="text-xs font-semibold text-ink truncate">
                      {language === "fr"
                        ? "Sélectionne une case sur l'arène"
                        : "Select any hex on the board"}
                    </div>
                    <div className="text-[10px] text-inkMuted">
                      {language === "fr"
                        ? "Clique sur + pour ajouter, ou glisse une carte directement"
                        : "Click + to add, or drag any card onto a hex"}
                    </div>
                  </div>
                </div>
              )}

              {/* Star Rating + Remove Unit */}
              <div className="flex items-center gap-1.5">
                <div className="inline-flex rounded-inner border border-white/10 bg-canvas p-0.5">
                  {[1, 2, 3, 4].map((st) => {
                    const activeStar = selectedUnitInfo
                      ? selectedUnitInfo.unit.star === st
                      : addStar === st;
                    return (
                      <button
                        key={st}
                        type="button"
                        onClick={() => handleSetStar(st)}
                        className={`rounded-md px-2 py-1 font-mono text-[11px] transition-colors ${
                          activeStar
                            ? "bg-gold/20 text-gold font-bold"
                            : "text-inkMuted hover:text-ink"
                        }`}
                      >
                        {st}★
                      </button>
                    );
                  })}
                </div>
                {selectedUnitInfo && (
                  <Button
                    variant="ghost"
                    size="sm"
                    onClick={handleRemoveSelected}
                    title={
                      language === "fr"
                        ? "Supprimer cette troupe (ou clic droit sur l'hexagone)"
                        : "Remove troop (or right-click hex)"
                    }
                  >
                    <Trash2 className="h-3.5 w-3.5 text-statusErr" />
                  </Button>
                )}
              </div>
            </div>

            {/* Picker Switcher: Troops (Cards) vs Equipment (Icons) */}
            <div className="flex items-center justify-between gap-2">
              <SegmentedControl
                options={[
                  {
                    value: "troops" as PickerTab,
                    label: language === "fr" ? "Troupes" : "Troops",
                  },
                  {
                    value: "equipment" as PickerTab,
                    label: language === "fr" ? "Équipements" : "Equipment",
                  },
                ]}
                value={pickerTab}
                onChange={setPickerTab}
                layoutId="lab-visual-picker-tab"
                tone="accent"
              />
              <span className="text-[10px] text-inkMuted">
                {seasonFilter === 12
                  ? language === "fr"
                    ? "Saison 12 active"
                    : "Active Season 12"
                  : seasonFilter === "all"
                  ? language === "fr"
                    ? "Grisé = hors S12 (verrouillé)"
                    : "Greyed = non-S12 (locked)"
                  : `Saison ${seasonFilter}`}
              </span>
            </div>

            {/* Visual Grid Content */}
            {pickerTab === "troops" ? (
              <TroopVisualPicker
                selectedTroopId={selectedUnitInfo?.unit.name ?? addTroopId}
                season={seasonFilter}
                language={language}
                onSelectTroop={handlePickTroop}
              />
            ) : (
              <div className="space-y-1.5">
                {!selectedUnitInfo && (
                  <div className="rounded-md border border-statusWarn/35 bg-statusWarn/10 px-2.5 py-1.5 text-[11px] text-statusWarn">
                    {language === "fr"
                      ? "Clique d'abord sur une troupe du plateau pour lui équiper un objet."
                      : "Select a unit on the board first to attach an equipment item."}
                  </div>
                )}
                <EquipmentVisualPicker
                  selectedItemId={selectedUnitInfo?.itemId ?? ""}
                  season={seasonFilter}
                  language={language}
                  disabled={!selectedUnitInfo}
                  onSelectItem={handleSetEquipment}
                />
              </div>
            )}
          </Card>
        </div>
      </div>
    </div>
  );
}
