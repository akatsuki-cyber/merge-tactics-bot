import { useCallback, useEffect, useMemo, useState } from "react";
import {
  FlaskConical,
  RefreshCw,
  Sparkles,
  RotateCcw,
  Swords,
  ArrowRight,
  Star,
  ShieldAlert,
  Play,
  ArrowLeft,
} from "lucide-react";
import {
  apiAnalyzeLabRound,
  apiGetLabLostRounds,
  apiSimulateLabCustom,
} from "../lib/tauri";
import type {
  LabAnalysisResult,
  LabLostRoundSummary,
  LabSimMetrics,
  LabTeamSpec,
  LabUnitSpec,
} from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";

interface LabViewProps {
  onBack?: () => void;
}

function troopLabel(name: string, labels?: Record<string, string>): string {
  if (labels && labels[name]) return labels[name];
  return name.replace(/_/g, " ");
}

function starText(star: number): string {
  return "★".repeat(Math.max(1, Math.min(4, star)));
}

function starColor(star: number): string {
  if (star >= 4) return "text-purple-300";
  if (star === 3) return "text-gold";
  if (star === 2) return "text-sky-300";
  return "text-inkMuted";
}

function winrateTone(wr: number): string {
  if (wr >= 60) return "text-statusOk";
  if (wr >= 40) return "text-statusWarn";
  return "text-statusErr";
}

export function LabView({ onBack }: LabViewProps) {
  const [lostRounds, setLostRounds] = useState<LabLostRoundSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [analysis, setAnalysis] = useState<LabAnalysisResult | null>(null);
  const [customSpec, setCustomSpec] = useState<LabTeamSpec | null>(null);
  const [customMetrics, setCustomMetrics] = useState<LabSimMetrics | null>(null);
  const [viewMode, setViewMode] = useState<"actual" | "optimal" | "custom">("optimal");
  const [selectedUnitIdx, setSelectedUnitIdx] = useState<number | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [simulating, setSimulating] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const loadRoundAnalysis = useCallback(async (matchId?: string, round?: number) => {
    setLoading(true);
    setError(null);
    setSelectedUnitIdx(null);
    try {
      const res = await apiAnalyzeLabRound(matchId, round, 100);
      if (!res.ok) {
        setError(res.error || "Impossible d'analyser cette manche.");
        setAnalysis(null);
        return;
      }
      setAnalysis(res);
      if (res.round_info?.id) setSelectedId(res.round_info.id);
      if (res.optimal?.spec) {
        setCustomSpec({
          ...res.optimal.spec,
          units: res.optimal.spec.units.map((u) => ({ ...u })),
        });
        setCustomMetrics(res.optimal.metrics);
        setViewMode("optimal");
      } else if (res.actual?.spec) {
        setCustomSpec({
          ...res.actual.spec,
          units: res.actual.spec.units.map((u) => ({ ...u })),
        });
        setCustomMetrics(res.actual.metrics);
        setViewMode("actual");
      }
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }, []);

  const refreshAll = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const list = await apiGetLabLostRounds(15);
      setLostRounds(list);
      const firstWithEnemy = list.find((r) => r.has_enemy_board) ?? list[0];
      if (firstWithEnemy) {
        await loadRoundAnalysis(firstWithEnemy.match_id, firstWithEnemy.round);
      } else {
        await loadRoundAnalysis();
      }
    } catch (e) {
      setError(String(e));
      setLoading(false);
    }
  }, [loadRoundAnalysis]);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const runCustomSim = useCallback(
    async (nextSpec: LabTeamSpec) => {
      if (!analysis?.enemy_spec) return;
      setSimulating(true);
      try {
        const res = await apiSimulateLabCustom({
          our_spec: nextSpec,
          enemy_spec: analysis.enemy_spec,
          modifier: analysis.round_info?.modifier || "none",
          seeds: 100,
        });
        if (res.ok && res.metrics) {
          setCustomMetrics(res.metrics);
        }
      } catch (e) {
        setError(String(e));
      } finally {
        setSimulating(false);
      }
    },
    [analysis]
  );

  const handleSelectMode = (mode: "actual" | "optimal") => {
    setSelectedUnitIdx(null);
    if (!analysis) return;
    if (mode === "actual" && analysis.actual) {
      setCustomSpec({
        ...analysis.actual.spec,
        units: analysis.actual.spec.units.map((u) => ({ ...u })),
      });
      setCustomMetrics(analysis.actual.metrics);
      setViewMode("actual");
    } else if (mode === "optimal" && analysis.optimal) {
      setCustomSpec({
        ...analysis.optimal.spec,
        units: analysis.optimal.spec.units.map((u) => ({ ...u })),
      });
      setCustomMetrics(analysis.optimal.metrics);
      setViewMode("optimal");
    }
  };

  const handleOwnCellClick = (r: number, c: number) => {
    if (!customSpec) return;
    const hitIdx = customSpec.units.findIndex((u) => u.row === r && u.col === c);

    if (selectedUnitIdx === null) {
      if (hitIdx !== -1) setSelectedUnitIdx(hitIdx);
      return;
    }

    if (selectedUnitIdx === hitIdx) {
      setSelectedUnitIdx(null);
      return;
    }

    const nextUnits = customSpec.units.map((u) => ({ ...u }));
    const src = nextUnits[selectedUnitIdx];
    if (hitIdx !== -1) {
      // Swap two units
      const dst = nextUnits[hitIdx];
      const sr = src.row;
      const sc = src.col;
      src.row = dst.row;
      src.col = dst.col;
      dst.row = sr;
      dst.col = sc;
    } else {
      // Move unit to empty hex
      src.row = r;
      src.col = c;
    }
    const nextSpec: LabTeamSpec = { ...customSpec, units: nextUnits };
    setCustomSpec(nextSpec);
    setSelectedUnitIdx(null);
    setViewMode("custom");
    void runCustomSim(nextSpec);
  };

  const labels = analysis?.round_info?.troop_labels;
  const itemLabels = analysis?.round_info?.item_labels;

  const itemByUnitIdx = useMemo(() => {
    const map = new Map<number, string[]>();
    if (!customSpec?.items) return map;
    for (const it of customSpec.items) {
      if (Array.isArray(it) && it.length >= 2 && typeof it[1] === "number") {
        const eq = itemLabels?.[it[0]] || it[0];
        const prev = map.get(it[1]) || [];
        prev.push(eq);
        map.set(it[1], prev);
      }
    }
    return map;
  }, [customSpec, itemLabels]);

  const enemyMap = useMemo(() => {
    const m = new Map<string, LabUnitSpec>();
    for (const u of analysis?.enemy_spec?.units || []) {
      m.set(`${u.row},${u.col}`, u);
    }
    return m;
  }, [analysis]);

  const ownMap = useMemo(() => {
    const m = new Map<string, { unit: LabUnitSpec; idx: number }>();
    (customSpec?.units || []).forEach((u, idx) => {
      m.set(`${u.row},${u.col}`, { unit: u, idx });
    });
    return m;
  }, [customSpec]);

  const actualWr = analysis?.actual?.metrics.winrate ?? 0;
  const optimalWr = analysis?.optimal?.metrics.winrate ?? 0;
  const activeWr = customMetrics?.winrate ?? actualWr;
  const deltaActive = Math.round((activeWr - actualWr) * 10) / 10;

  return (
    <div className="mx-auto max-w-6xl space-y-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          {onBack && (
            <Button variant="secondary" size="sm" onClick={onBack}>
              <ArrowLeft className="h-3.5 w-3.5" />
              Retour
            </Button>
          )}
          <div>
            <h1 className="type-title flex items-center gap-2 text-ink">
              <FlaskConical className="h-5 w-5 text-accent" />
              Laboratoire · Contre-Placement
            </h1>
            <p className="type-caption text-inkMuted mt-0.5">
              Rejoue la dernière manche perdue dans FastFight 2D Hex et teste comment placer tes cartes pour gagner.
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {lostRounds.length > 0 && (
            <select
              aria-label="Choisir une manche perdue"
              value={selectedId}
              onChange={(e) => {
                const picked = lostRounds.find((r) => r.id === e.target.value);
                if (picked) {
                  setSelectedId(picked.id);
                  void loadRoundAnalysis(picked.match_id, picked.round);
                }
              }}
              className="h-8 rounded-inner border border-white/15 bg-surface px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
            >
              {lostRounds.map((r) => (
                <option key={r.id} value={r.id} className="bg-canvas text-ink">
                  R{r.round} · {r.modifier_label} · {r.ts.slice(5, 16)}{" "}
                  {r.has_enemy_board ? `(${r.enemy_count} adv.)` : "(sans scout)"}
                </option>
              ))}
            </select>
          )}
          <Button variant="secondary" size="sm" loading={loading} onClick={refreshAll}>
            <RefreshCw className="h-3.5 w-3.5" />
            Actualiser
          </Button>
        </div>
      </div>

      {error && (
        <Card className="border-statusErr/40 bg-statusErr/10 p-3 text-xs text-statusErr flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </Card>
      )}

      {loading && !analysis ? (
        <Card className="p-8 text-center text-xs text-inkMuted">
          Reconstruction de la dernière manche perdue et recherche du placement optimal via FastFight...
        </Card>
      ) : analysis ? (
        <>
          {/* KPI Comparison Row */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
            <Card className="p-3.5 space-y-1">
              <div className="flex items-center justify-between">
                <span className="type-overline text-inkMuted">Placement réel (manche perdue)</span>
                <span className="font-mono text-[10px] text-inkMuted">
                  {analysis.actual?.metrics.backend === "rust" ? "Rust v2" : "Python"}
                </span>
              </div>
              <div className={`type-kpi tabular-nums ${winrateTone(actualWr)}`}>
                {actualWr.toFixed(1)}%
              </div>
              <div className="type-caption text-inkMuted font-mono tabular-nums">
                Dégâts infligés {analysis.actual?.metrics.avg_dmg_dealt} · subis{" "}
                {analysis.actual?.metrics.avg_dmg_taken} · {analysis.actual?.metrics.avg_duration_s}s
              </div>
            </Card>

            <Card className="p-3.5 space-y-1 border-accent/35 bg-accent/[0.04]">
              <div className="flex items-center justify-between">
                <span className="type-overline text-accent">Placement optimal trouvé</span>
                {(analysis.delta_winrate ?? 0) > 0 && (
                  <span className="rounded-full border border-statusOk/35 bg-statusOk/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-statusOk">
                    +{analysis.delta_winrate?.toFixed(1)} pts
                  </span>
                )}
              </div>
              <div className={`type-kpi tabular-nums ${winrateTone(optimalWr)}`}>
                {optimalWr.toFixed(1)}%
              </div>
              <div className="type-caption text-inkMuted font-mono tabular-nums truncate">
                Dégâts infligés {analysis.optimal?.metrics.avg_dmg_dealt} · subis{" "}
                {analysis.optimal?.metrics.avg_dmg_taken} · {analysis.optimal?.strategy}
              </div>
            </Card>

            <Card className="p-3.5 space-y-1">
              <div className="flex items-center justify-between">
                <span className="type-overline text-inkMuted">
                  {viewMode === "custom"
                    ? "Ton placement testé"
                    : viewMode === "optimal"
                    ? "Affichage : Optimal"
                    : "Affichage : Réel"}
                </span>
                {simulating && (
                  <span className="font-mono text-[10px] text-accent animate-pulse">
                    Simulation...
                  </span>
                )}
              </div>
              <div className="flex items-baseline gap-2">
                <span className={`type-kpi tabular-nums ${winrateTone(activeWr)}`}>
                  {activeWr.toFixed(1)}%
                </span>
                {deltaActive !== 0 && (
                  <span
                    className={`font-mono text-xs font-semibold ${
                      deltaActive > 0 ? "text-statusOk" : "text-statusErr"
                    }`}
                  >
                    ({deltaActive > 0 ? "+" : ""}
                    {deltaActive.toFixed(1)} pts)
                  </span>
                )}
              </div>
              <div className="type-caption text-inkMuted">
                Clique une de tes cartes puis une case pour tester un autre placement.
              </div>
            </Card>
          </div>

          {/* Main Grid + Recommendations */}
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            {/* Interactive 8x5 Battlefield */}
            <Card className="p-4 lg:col-span-8 space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs text-inkMuted">
                  <Swords className="h-4 w-4 text-accent" />
                  <span>
                    Manche <strong className="text-ink">R{analysis.round_info?.round}</strong> ·{" "}
                    <strong className="text-ink">{analysis.round_info?.modifier_label}</strong>
                  </span>
                </div>
                <div className="flex flex-wrap items-center gap-1.5">
                  <Button
                    variant={viewMode === "actual" ? "primary" : "secondary"}
                    size="sm"
                    onClick={() => handleSelectMode("actual")}
                  >
                    <RotateCcw className="h-3 w-3" />
                    Placement réel
                  </Button>
                  <Button
                    variant={viewMode === "optimal" ? "primary" : "secondary"}
                    size="sm"
                    onClick={() => handleSelectMode("optimal")}
                  >
                    <Sparkles className="h-3 w-3" />
                    Placement optimal
                  </Button>
                  {customSpec && (
                    <Button
                      variant="secondary"
                      size="sm"
                      loading={simulating}
                      onClick={() => void runCustomSim(customSpec)}
                    >
                      <Play className="h-3 w-3" />
                      Re-simuler
                    </Button>
                  )}
                </div>
              </div>

              {/* Enemy Half (Rows 3 down to 0) */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px] font-medium text-statusErr/90">
                  <span>Adversaire ({analysis.enemy_spec?.units.length || 0} unités)</span>
                  <span className="font-mono text-[10px] text-inkMuted">
                    Source : {analysis.round_info?.enemy_source}
                  </span>
                </div>
                <div className="space-y-1">
                  {[3, 2, 1, 0].map((r) => (
                    <div key={`en-${r}`} className="grid grid-cols-5 gap-1.5">
                      {[0, 1, 2, 3, 4].map((c) => {
                        const u = enemyMap.get(`${r},${c}`);
                        return (
                          <div
                            key={`en-${r}-${c}`}
                            className={`flex min-h-[54px] flex-col items-center justify-center rounded-inner border px-1.5 py-1 text-center ${
                              u
                                ? "border-statusErr/40 bg-statusErr/12 text-ink"
                                : "border-white/[0.06] bg-canvas/50 text-inkMuted/30"
                            }`}
                          >
                            {u ? (
                              <>
                                <span className="text-[11px] font-semibold leading-tight truncate max-w-full">
                                  {troopLabel(u.name, labels)}
                                </span>
                                <span className={`text-[10px] font-mono ${starColor(u.star)}`}>
                                  {starText(u.star)}
                                </span>
                              </>
                            ) : (
                              <span className="font-mono text-[9px]">
                                {r},{c}
                              </span>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  ))}
                </div>
              </div>

              {/* Center River Divider */}
              <div className="flex items-center gap-2 py-0.5">
                <div className="h-px flex-1 bg-white/10" />
                <span className="font-mono text-[10px] uppercase tracking-wider text-inkMuted">
                  Ligne de front
                </span>
                <div className="h-px flex-1 bg-white/10" />
              </div>

              {/* Our Half (Rows 0 down to 3 — Interactive) */}
              <div className="space-y-1.5">
                <div className="flex items-center justify-between text-[11px] font-medium text-accent">
                  <span>Ton plateau ({customSpec?.units.length || 0} unités · cliquable)</span>
                  {selectedUnitIdx !== null && customSpec && (
                    <span className="text-gold">
                      Sélection : {troopLabel(customSpec.units[selectedUnitIdx].name, labels)} — clique une case cible
                    </span>
                  )}
                </div>
                <div className="space-y-1">
                  {[0, 1, 2, 3].map((r) => (
                    <div key={`own-${r}`} className="grid grid-cols-5 gap-1.5">
                      {[0, 1, 2, 3, 4].map((c) => {
                        const hit = ownMap.get(`${r},${c}`);
                        const isSel = hit !== undefined && hit.idx === selectedUnitIdx;
                        const itemsHere = hit ? itemByUnitIdx.get(hit.idx) : undefined;
                        return (
                          <button
                            key={`own-${r}-${c}`}
                            type="button"
                            onClick={() => handleOwnCellClick(r, c)}
                            className={`press-tactile flex min-h-[58px] flex-col items-center justify-center rounded-inner border px-1.5 py-1 text-center transition-all ${
                              isSel
                                ? "border-gold bg-gold/20 ring-2 ring-gold/60 text-ink"
                                : hit
                                ? "border-accent/45 bg-accent/15 hover:bg-accent/25 text-ink"
                                : selectedUnitIdx !== null
                                ? "border-dashed border-accent/40 bg-accent/[0.04] hover:bg-accent/10 text-inkMuted"
                                : "border-white/[0.07] bg-canvas/60 hover:bg-white/[0.04] text-inkMuted/40"
                            }`}
                          >
                            {hit ? (
                              <>
                                <span className="text-[11px] font-semibold leading-tight truncate max-w-full">
                                  {troopLabel(hit.unit.name, labels)}
                                </span>
                                <span className={`text-[10px] font-mono ${starColor(hit.unit.star)}`}>
                                  {starText(hit.unit.star)}
                                </span>
                                {itemsHere && itemsHere.length > 0 && (
                                  <span
                                    title={itemsHere.join(", ")}
                                    className="mt-0.5 inline-flex items-center gap-0.5 rounded bg-gold/20 px-1 text-[9px] text-gold truncate max-w-full"
                                  >
                                    <Star className="h-2.5 w-2.5 fill-gold" />
                                    {itemsHere[0].split(" ")[0]}
                                  </span>
                                )}
                              </>
                            ) : (
                              <span className="font-mono text-[9px]">
                                {r},{c}
                              </span>
                            )}
                          </button>
                        );
                      })}
                    </div>
                  ))}
                </div>
              </div>
            </Card>

            {/* Tactical Recommendations Panel */}
            <Card className="p-4 lg:col-span-4 flex flex-col justify-between gap-4">
              <div className="space-y-3">
                <h2 className="type-section text-ink flex items-center gap-2">
                  <Sparkles className="h-4 w-4 text-accent" />
                  Comment gagner cette manche
                </h2>
                <ul className="space-y-2 text-xs">
                  {(analysis.recommendations || []).map((rec, i) => (
                    <li
                      key={i}
                      className="flex items-start gap-2 rounded-inner border border-white/[0.07] bg-canvas/70 p-2.5 text-ink"
                    >
                      <ArrowRight className="mt-0.5 h-3.5 w-3.5 shrink-0 text-accent" />
                      <span className="leading-relaxed">{rec}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="rounded-inner border border-white/[0.07] bg-canvas/60 p-3 text-[11px] text-inkMuted space-y-1">
                <div className="font-semibold text-ink">Astuce Bac à Sable</div>
                <p className="leading-relaxed">
                  Ligne <span className="font-mono text-ink">0</span> = ligne de front (tanks/mêlée),
                  ligne <span className="font-mono text-ink">3</span> = ligne arrière (tireurs/carries).
                  Chaque déplacement relance 100 combats 2D Hex sur FastFight.
                </p>
              </div>
            </Card>
          </div>
        </>
      ) : null}
    </div>
  );
}
