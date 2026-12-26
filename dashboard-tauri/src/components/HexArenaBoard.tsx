import { useState } from "react";
import { motion } from "motion/react";
import { Plus } from "lucide-react";
import type { AppLanguage, LabTeam } from "../lib/types";
import {
  WIKI_EQUIP_MAP,
  WIKI_TRAIT_MAP,
  WIKI_TROOP_MAP,
  computeActiveSynergies,
  localizedWikiName,
} from "../lib/season12";
import { RulerVisualPicker } from "./VisualAssetPickers";
import { SPRING_FLUID } from "../lib/motion";

export type ArenaSide = "A" | "B";

export interface ArenaSlot {
  side: ArenaSide;
  row: number;
  col: number;
}

interface HexArenaBoardProps {
  teamA: LabTeam;
  teamB: LabTeam;
  selected: ArenaSlot | null;
  language: AppLanguage;
  onHexClick: (side: ArenaSide, row: number, col: number) => void;
  onMoveUnit: (
    side: ArenaSide,
    fromRow: number,
    fromCol: number,
    toRow: number,
    toCol: number
  ) => void;
  onRemoveUnit: (side: ArenaSide, row: number, col: number) => void;
  onDropTroop: (side: ArenaSide, row: number, col: number, troopId: string) => void;
  onDropEquipment: (side: ArenaSide, row: number, col: number, itemId: string) => void;
  onChangeRuler: (side: ArenaSide, rulerId: string) => void;
}

const COLS = [0, 1, 2, 3, 4];

const HEX_CLIP = "polygon(50% 0%, 100% 25%, 100% 75%, 50% 100%, 0% 75%, 0% 25%)";

function starBadgeStyle(star: number): string {
  if (star >= 4) return "bg-sky-100 text-slate-900 border-white/80 shadow-sm";
  if (star === 3) return "bg-amber-400 text-slate-950 border-amber-200 shadow-sm";
  if (star === 2) return "bg-slate-200 text-slate-900 border-white/60";
  return "bg-amber-800/95 text-amber-100 border-amber-600/70";
}

function starText(star: number): string {
  return "★".repeat(Math.max(1, Math.min(4, star)));
}

export function HexArenaBoard({
  teamA,
  teamB,
  selected,
  language,
  onHexClick,
  onMoveUnit,
  onRemoveUnit,
  onDropTroop,
  onDropEquipment,
  onChangeRuler,
}: HexArenaBoardProps) {
  const [dragging, setDragging] = useState<ArenaSlot | null>(null);
  const [dragOver, setDragOver] = useState<ArenaSlot | null>(null);

  const synsA = computeActiveSynergies(teamA.units).filter((s) => s.tier >= 2);
  const synsB = computeActiveSynergies(teamB.units).filter((s) => s.tier >= 2);

  const renderRulerBar = (side: ArenaSide, team: LabTeam) => {
    const isEnemy = side === "B";
    const syns = isEnemy ? synsB : synsA;
    return (
      <div className="flex flex-wrap items-center justify-between gap-2 px-1">
        <div className="flex items-center gap-2.5 min-w-0">
          <RulerVisualPicker
            selectedRulerId={team.ruler}
            language={language}
            variant="avatar"
            tone={isEnemy ? "enemy" : "accent"}
            placement={isEnemy ? "bottom" : "top"}
            onSelectRuler={(rid) => onChangeRuler(side, rid)}
          />
          <div className="flex items-center gap-1.5 min-w-0">
            <span
              className={`h-1.5 w-1.5 rounded-full shrink-0 ${
                isEnemy ? "bg-statusErr" : "bg-accent"
              }`}
            />
            <span className="text-xs font-semibold text-ink">
              {isEnemy
                ? language === "fr"
                  ? "Adversaire"
                  : "Opponent"
                : language === "fr"
                ? "Ton plateau"
                : "Your Board"}
            </span>
            <span className="font-mono text-[10px] text-inkMuted tabular-nums">
              {team.units.length}/7
            </span>
          </div>
        </div>

        {/* Visual Trait Icons Strip (recomputed live from team.units) */}
        <div className="flex flex-wrap items-center justify-end gap-1">
          {syns.length === 0 ? (
            <span className="text-[10px] text-inkMuted/70">
              {language === "fr" ? "0 synergie active" : "No active trait"}
            </span>
          ) : (
            syns.map((s) => {
              const tr = WIKI_TRAIT_MAP[s.trait];
              const trName = localizedWikiName(tr, language, s.trait);
              const nextStep = s.count >= 6 ? 6 : s.count >= 4 ? 6 : 4;
              const tierCls =
                s.tier >= 6
                  ? "border-gold/60 bg-gold/20 text-gold"
                  : s.tier >= 4
                  ? "border-accent/55 bg-accent/15 text-accent"
                  : "border-statusOk/45 bg-statusOk/15 text-statusOk";
              return (
                <motion.div
                  key={`${side}-${s.trait}-${s.count}`}
                  initial={{ scale: 0.84, opacity: 0.7 }}
                  animate={{ scale: 1, opacity: 1 }}
                  transition={SPRING_FLUID}
                  title={`${trName} · ${s.count}/${nextStep} (${
                    language === "fr"
                      ? `Palier ${s.tier} actif`
                      : `Tier ${s.tier} active`
                  })`}
                  className={`inline-flex items-center gap-1 rounded-full border px-1.5 py-0.5 ${tierCls}`}
                >
                  {tr?.image && (
                    <img
                      src={tr.image}
                      alt=""
                      decoding="sync"
                      className="h-3.5 w-3.5 object-contain"
                    />
                  )}
                  <span className="font-mono text-[10px] font-bold leading-none tabular-nums">
                    {s.count}
                  </span>
                </motion.div>
              );
            })
          )}
        </div>
      </div>
    );
  };

  // All 8 arena rows rendered as one continuous interlocking Merge Tactics grass field:
  // Top 4 rows = Enemy B (row 3 -> 0), Bottom 4 rows = Player A (row 0 -> 3)
  const arenaRows: Array<{ side: ArenaSide; row: number; globalRow: number }> = [
    { side: "B", row: 3, globalRow: 0 },
    { side: "B", row: 2, globalRow: 1 },
    { side: "B", row: 1, globalRow: 2 },
    { side: "B", row: 0, globalRow: 3 },
    { side: "A", row: 0, globalRow: 4 },
    { side: "A", row: 1, globalRow: 5 },
    { side: "A", row: 2, globalRow: 6 },
    { side: "A", row: 3, globalRow: 7 },
  ];

  return (
    <div className="space-y-2">
      {/* Top Enemy Ruler & Active Synergies */}
      {renderRulerBar("B", teamB)}

      {/* Merge Tactics Stone Frame + Interlocking Hex Grass Turf (tightly fitted, zero wasted side borders) */}
      <div className="relative mx-auto w-fit max-w-full rounded-2xl border-2 border-[#6e6b62]/60 bg-gradient-to-b from-[#2f3528] via-[#2b3124] to-[#262d21] p-2 shadow-card">
        {/* Top wooden bench accent */}
        <div className="mx-auto mb-1.5 flex w-[76%] items-center justify-center gap-1 rounded-md border border-[#d6a938]/55 bg-[#7a5228]/80 px-1.5 py-0.5 shadow-inner">
          {[0, 1, 2, 3, 4].map((slot) => (
            <div
              key={`top-bench-${slot}`}
              className="h-2 flex-1 rounded-[3px] border border-[#4a2e12]/60 bg-[#9b6b37]/80"
            />
          ))}
        </div>

        {/* Continuous 8x5 Interlocking Pointy-Top Hex Grid — enlarged 70x78 hexes */}
        <div className="relative mx-auto flex flex-col items-center overflow-visible rounded-xl border border-[#4d6e26]/75 bg-[#4d751f] px-6 py-2.5 shadow-inner">
          {arenaRows.map(({ side, row, globalRow }, rIdx) => {
            const team = side === "A" ? teamA : teamB;
            const isEnemy = side === "B";
            const stagger = (globalRow & 1) === 1;
            const canAddHere = team.units.length < 8;

            return (
              <div
                key={`${side}-${row}`}
                className={`relative flex items-center justify-center ${
                  rIdx > 0 ? "-mt-[18px]" : ""
                }`}
                style={{
                  transform: stagger ? "translateX(18.5px)" : "translateX(-18.5px)",
                }}
              >
                {/* Subtle midline boundary separating Enemy side (top 4) and Your side (bottom 4) */}
                {globalRow === 4 && (
                  <div
                    className="pointer-events-none absolute -top-[1px] left-[-14px] right-[-14px] z-20 h-[2px] rounded-full bg-gradient-to-r from-transparent via-white/30 to-transparent"
                    style={{ transform: "translateX(18.5px)" }}
                  />
                )}

                <div className="flex items-center gap-[4px]">
                  {COLS.map((col) => {
                    const uIdx = team.units.findIndex(
                      (u) => u.row === row && u.col === col
                    );
                    const unit = uIdx !== -1 ? team.units[uIdx] : null;
                    const troop = unit ? WIKI_TROOP_MAP[unit.name] : null;
                    const itemEntry =
                      uIdx !== -1
                        ? team.items.find(([, idx]) => idx === uIdx)
                        : undefined;
                    const itemMeta = itemEntry
                      ? WIKI_EQUIP_MAP[itemEntry[0]]
                      : undefined;
                    const isSel =
                      selected?.side === side &&
                      selected.row === row &&
                      selected.col === col;
                    const isDropTarget =
                      dragOver?.side === side &&
                      dragOver.row === row &&
                      dragOver.col === col;

                    // Alternating Merge Tactics grass turf checker tones (subtle contrast between Enemy vs Yours)
                    const altGrass = (globalRow + col) % 2 === 0;
                    const emptyFill = isSel
                      ? isEnemy
                        ? "bg-[#6f3330]"
                        : "bg-[#1e4964]"
                      : isEnemy
                      ? altGrass
                        ? "bg-[#68982c] hover:bg-[#79ad38]"
                        : "bg-[#5d8925] hover:bg-[#6fa031]"
                      : altGrass
                      ? "bg-[#7cb536] hover:bg-[#8ec945]"
                      : "bg-[#6ea32e] hover:bg-[#80ba3a]";

                    const borderFill = isSel
                      ? isEnemy
                        ? "bg-statusErr shadow-[0_0_16px_rgba(255,69,58,0.8)]"
                        : "bg-accent shadow-[0_0_16px_rgba(50,173,230,0.85)]"
                      : isDropTarget
                      ? "bg-gold shadow-[0_0_16px_rgba(245,194,73,0.85)]"
                      : unit
                      ? isEnemy
                        ? "bg-statusErr/90"
                        : "bg-accent/90"
                      : "bg-[#43681a]/85";

                    const titleText = unit
                      ? `${localizedWikiName(troop ?? undefined, language, unit.name)} ${unit.star}★${
                          itemMeta
                            ? ` · ${localizedWikiName(itemMeta, language, itemMeta.id)}`
                            : ""
                        } — ${
                          language === "fr"
                            ? "glisser pour déplacer/swap · clic droit pour supprimer"
                            : "drag to move/swap · right-click to remove"
                        }`
                      : language === "fr"
                      ? `Case libre — clic gauche (+) pour ajouter une carte`
                      : `Empty hex — left-click (+) to add a troop`;

                    return (
                      <div
                        key={`${side}-${row}-${col}`}
                        className="relative h-[78px] w-[70px] shrink-0"
                        onDragOver={(e) => {
                          const types = Array.from(e.dataTransfer.types || []);
                          const isInternalSameSide = Boolean(dragging && dragging.side === side);
                          const isTroopDrop = types.includes("application/x-mt-troop");
                          const isEquipDrop = Boolean(unit && types.includes("application/x-mt-equip"));
                          if (isInternalSameSide || isTroopDrop || isEquipDrop) {
                            e.preventDefault();
                            if (
                              !dragOver ||
                              dragOver.side !== side ||
                              dragOver.row !== row ||
                              dragOver.col !== col
                            ) {
                              setDragOver({ side, row, col });
                            }
                          }
                        }}
                        onDragLeave={() => {
                          if (
                            dragOver?.side === side &&
                            dragOver.row === row &&
                            dragOver.col === col
                          ) {
                            setDragOver(null);
                          }
                        }}
                        onDrop={(e) => {
                          e.preventDefault();
                          const troopId = e.dataTransfer.getData("application/x-mt-troop");
                          const equipId = e.dataTransfer.getData("application/x-mt-equip");
                          if (troopId) {
                            onDropTroop(side, row, col, troopId);
                          } else if (equipId && unit) {
                            onDropEquipment(side, row, col, equipId);
                          } else if (dragging && dragging.side === side) {
                            if (dragging.row !== row || dragging.col !== col) {
                              onMoveUnit(
                                side,
                                dragging.row,
                                dragging.col,
                                row,
                                col
                              );
                            }
                          }
                          setDragging(null);
                          setDragOver(null);
                        }}
                      >
                        <motion.button
                          type="button"
                          draggable={Boolean(unit)}
                          onDragStart={() => {
                            if (unit) setDragging({ side, row, col });
                          }}
                          onDragEnd={() => {
                            setDragging(null);
                            setDragOver(null);
                          }}
                          onContextMenu={(e) => {
                            if (unit) {
                              e.preventDefault();
                              onRemoveUnit(side, row, col);
                            }
                          }}
                          whileHover={{ scale: unit ? 1.05 : 1.03 }}
                          whileTap={{ scale: 0.94 }}
                          transition={SPRING_FLUID}
                          onClick={() => onHexClick(side, row, col)}
                          aria-label={titleText}
                          title={titleText}
                          className={`group relative flex h-full w-full items-center justify-center p-[2.5px] transition-colors ${borderFill} ${
                            isSel ? "z-20" : unit ? "z-10" : "z-0"
                          }`}
                          style={{ clipPath: HEX_CLIP }}
                        >
                          <div
                            className={`relative flex h-full w-full items-center justify-center overflow-hidden ${
                              unit ? "bg-[#141a22]" : emptyFill
                            }`}
                            style={{ clipPath: HEX_CLIP }}
                          >
                            {unit && troop?.image ? (
                              <img
                                src={troop.image}
                                alt=""
                                decoding="sync"
                                draggable={false}
                                className="h-full w-full object-cover scale-105 transition-transform duration-200 group-hover:scale-110"
                              />
                            ) : unit ? (
                              <span className="text-[10px] font-bold text-white">
                                {unit.name.slice(0, 3).toUpperCase()}
                              </span>
                            ) : canAddHere ? (
                              <span
                                className={`flex h-6 w-6 items-center justify-center rounded-full transition-all duration-150 ${
                                  isSel
                                    ? isEnemy
                                      ? "bg-statusErr/30 text-white scale-110"
                                      : "bg-accent/35 text-white scale-110"
                                    : "bg-black/15 text-white/45 group-hover:bg-black/30 group-hover:text-white group-hover:scale-110"
                                }`}
                              >
                                <Plus className="h-3.5 w-3.5 stroke-[2.5]" />
                              </span>
                            ) : null}
                          </div>
                        </motion.button>

                        {/* Floating Star Badge (perched cleanly above hex clip) */}
                        {unit && (
                          <div
                            className={`pointer-events-none absolute -top-1 left-1/2 z-30 -translate-x-1/2 rounded-full border px-1.5 py-[1px] font-mono text-[9px] font-bold leading-none tracking-tighter ${starBadgeStyle(
                              unit.star
                            )}`}
                          >
                            {starText(unit.star)}
                          </div>
                        )}

                        {/* Floating Bound Equipment Icon */}
                        {unit && itemMeta?.image && (
                          <div
                            title={localizedWikiName(itemMeta, language, itemMeta.id)}
                            className="pointer-events-none absolute -bottom-0.5 -right-0.5 z-30 flex h-6 w-6 items-center justify-center overflow-hidden rounded-full border border-gold/85 bg-[#12161e] p-0.5 shadow-md"
                          >
                            <img
                              src={itemMeta.image}
                              alt=""
                              decoding="sync"
                              className="h-full w-full object-contain"
                            />
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
        </div>

        {/* Bottom wooden bench accent */}
        <div className="mx-auto mt-1.5 flex w-[76%] items-center justify-center gap-1 rounded-md border border-[#d6a938]/55 bg-[#7a5228]/80 px-1.5 py-0.5 shadow-inner">
          {[0, 1, 2, 3, 4].map((slot) => (
            <div
              key={`bot-bench-${slot}`}
              className="h-2 flex-1 rounded-[3px] border border-[#4a2e12]/60 bg-[#9b6b37]/80"
            />
          ))}
        </div>
      </div>

      {/* Bottom Player Ruler & Active Synergies */}
      {renderRulerBar("A", teamA)}

      {/* Compact Gesture Legend */}
      <div className="flex flex-wrap items-center justify-center gap-x-3 gap-y-0.5 pt-0.5 text-[10px] text-inkMuted/85">
        <span>
          <strong className="text-ink/90">+</strong>{" "}
          {language === "fr" ? "Clic gauche : ajouter" : "Left-click: add"}
        </span>
        <span className="text-white/20">·</span>
        <span>
          {language === "fr" ? "Glisser : déplacer / swap" : "Drag: move / swap"}
        </span>
        <span className="text-white/20">·</span>
        <span>
          {language === "fr" ? "Clic droit : supprimer" : "Right-click: delete"}
        </span>
      </div>
    </div>
  );
}
