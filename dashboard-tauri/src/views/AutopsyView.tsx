import { useEffect, useMemo, useState } from "react";
import {
  FileSearch,
  Film,
  Swords,
  Share2,
  Eye,
  EyeOff,
  RefreshCw,
  Heart,
  Zap,
  AlertTriangle,
  CheckCircle2,
  ArrowRight,
} from "lucide-react";
import type {
  AutopsyMatchDetail,
  AutopsyMatchSummary,
  AutopsyRoundRecord,
  LabUnit,
} from "../lib/types";
import type { CombatLabSeed } from "./CombatLabView";
import type { VictoryCardInput } from "../lib/victoryCard";
import { TROOP_MAP } from "../lib/season12";
import {
  apiGetAutopsyMatch,
  apiListAutopsyMatches,
  apiReadFlightFrame,
} from "../lib/tauri";
import { Button, Card, SegmentedControl } from "../components/ui/Primitives";

interface AutopsyViewProps {
  onSendToLab: (seed: CombatLabSeed) => void;
  onShareCard: (card: VictoryCardInput) => void;
  onNotify: (tone: "ok" | "info" | "error", text: string) => void;
}

type SubTab = "rounds" | "replay";

function copiesToStar(cnt: number): number {
  if (cnt >= 8) return 4;
  if (cnt >= 4) return 3;
  if (cnt >= 2) return 2;
  return 1;
}

function buildLabSeedFromRound(
  detail: AutopsyMatchDetail,
  round: AutopsyRoundRecord
): CombatLabSeed {
  const teamAUnits: LabUnit[] = [];
  for (const [posKey, name] of Object.entries(round.board_map || {})) {
    const parts = posKey.split(",");
    const r = Number(parts[0]);
    const c = Number(parts[1]);
    if (!Number.isFinite(r) || !Number.isFinite(c)) continue;
    teamAUnits.push({
      name,
      star: copiesToStar(round.copies?.[name] ?? 1),
      row: Math.max(0, Math.min(3, r)),
      col: Math.max(0, Math.min(4, c)),
    });
  }
  if (teamAUnits.length === 0) {
    let col = 0;
    for (const [name, cnt] of Object.entries(round.copies || {}).slice(0, 6)) {
      const role = TROOP_MAP[name]?.role ?? "mid";
      teamAUnits.push({
        name,
        star: copiesToStar(cnt),
        row: role === "front" ? 0 : role === "back" ? 3 : 1,
        col: col++ % 5,
      });
    }
  }

  // Extract scouted opponent units if available, else realistic mirror-strength opponent
  const namedOpp: string[] = Array.isArray(round.scout_intel?.named_units)
    ? (round.scout_intel?.named_units as unknown[])
        .map((x) => (typeof x === "string" ? x : ""))
        .filter(Boolean)
    : [];

  const teamBUnits: LabUnit[] = [];
  if (namedOpp.length > 0) {
    let bCol = 0;
    for (const raw of namedOpp.slice(0, 6)) {
      const name = raw.replace(/\(.*?\)/g, "").trim();
      const role = TROOP_MAP[name]?.role ?? "mid";
      teamBUnits.push({
        name: TROOP_MAP[name] ? name : "knight",
        star: Math.max(1, Math.min(3, Math.ceil(round.round / 2))),
        row: role === "front" ? 0 : role === "back" ? 3 : 1,
        col: bCol++ % 5,
      });
    }
  } else {
    teamBUnits.push(
      { name: "mega_knight", star: 2, row: 0, col: 2 },
      { name: "pekka", star: 2, row: 0, col: 0 },
      { name: "bandit", star: 2, row: 1, col: 4 },
      { name: "princess", star: 2, row: 3, col: 3 }
    );
  }

  const combatMod =
    round.modifier === "bebida_monstruosa" || round.modifier === "ultimo_esfuerzo"
      ? round.modifier
      : "none";

  return {
    label: `Match ${detail.match_id.slice(-6)} · Round ${round.round}`,
    modifier: combatMod,
    teamA: {
      units: teamAUnits,
      items: [],
      ruler: round.ruler || "royale_king",
      rounds_lost: 1,
    },
    teamB: {
      units: teamBUnits,
      items: [],
      ruler: "barbarian_king",
      rounds_lost: 1,
    },
  };
}

export function AutopsyView({ onSendToLab, onShareCard, onNotify }: AutopsyViewProps) {
  const [matches, setMatches] = useState<AutopsyMatchSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<AutopsyMatchDetail | null>(null);
  const [subTab, setSubTab] = useState<SubTab>("rounds");
  const [roundIdx, setRoundIdx] = useState<number>(0);
  const [frameIdx, setFrameIdx] = useState<number>(0);
  const [frameSrc, setFrameSrc] = useState<string | null>(null);
  const [showSvgOverlay, setShowSvgOverlay] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);

  const loadList = async () => {
    setLoading(true);
    try {
      const list = await apiListAutopsyMatches(30);
      setMatches(list);
      if (list.length > 0 && !selectedId) {
        setSelectedId(list[0].match_id);
      }
    } catch (e) {
      onNotify("error", String(e));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadList();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (!selectedId) return;
    let alive = true;
    setLoading(true);
    apiGetAutopsyMatch(selectedId)
      .then((d) => {
        if (!alive) return;
        setDetail(d);
        setRoundIdx(Math.max(0, d.rounds.length - 1));
        setFrameIdx(0);
        setFrameSrc(null);
      })
      .catch((e) => alive && onNotify("error", String(e)))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [selectedId, onNotify]);

  const activeFrame = detail?.frames[frameIdx] ?? null;

  useEffect(() => {
    if (subTab !== "replay" || !detail || !activeFrame) return;
    let alive = true;
    apiReadFlightFrame(detail.match_id, activeFrame.filename)
      .then((src) => alive && setFrameSrc(src))
      .catch((e) => alive && onNotify("info", String(e)));
    return () => {
      alive = false;
    };
  }, [subTab, detail, activeFrame, onNotify]);

  const activeRound = detail?.rounds[roundIdx] ?? null;

  const handleOpenVictoryCard = () => {
    if (!detail) return;
    const lastRound = detail.rounds[detail.rounds.length - 1];
    const copies = lastRound?.copies ?? {};
    const stars3 = Object.values(copies).filter((c) => c >= 4).length;
    const stars2p = Object.values(copies).filter((c) => c >= 2).length;
    onShareCard({
      place: detail.final_place ?? 2,
      modifier: detail.modifier,
      round: lastRound ? `R${lastRound.round}` : "R?",
      duration_s: Math.max(120, detail.rounds.length * 48),
      stars_3: stars3,
      stars_2plus: stars2p,
      synergies: lastRound?.active_synergies ?? [],
      rulerLabel: detail.ruler.replace(/_/g, " "),
      timestamp: lastRound?.ts,
    });
  };

  const overlayNodes = useMemo(() => {
    if (!activeFrame) return [];
    if (activeFrame.onnx_board && activeFrame.onnx_board.length > 0) {
      return activeFrame.onnx_board
        .filter((u) => typeof u.row === "number" && typeof u.col === "number")
        .map((u) => ({
          row: u.row as number,
          col: u.col as number,
          name: u.name || "unit",
          star: u.star || 1,
          conf: u.conf,
        }));
    }
    return Object.entries(activeFrame.board_map || {})
      .map(([k, name]) => {
        const [r, c] = k.split(",").map(Number);
        return { row: r, col: c, name, star: 1, conf: undefined };
      })
      .filter((x) => Number.isFinite(x.row) && Number.isFinite(x.col));
  }, [activeFrame]);

  return (
    <div className="mx-auto max-w-6xl space-y-3">
      {/* Header Toolbar */}
      <Card className="p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FileSearch className="h-4 w-4 text-accent" />
            <span className="text-sm font-semibold text-ink">
              Autopsie des Décisions & Replay Studio
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              options={[
                { value: "rounds" as SubTab, label: "Autopsie par Round" },
                { value: "replay" as SubTab, label: `Replay Visuel (${detail?.frames.length ?? 0})` },
              ]}
              value={subTab}
              onChange={setSubTab}
              layoutId="autopsy-subtab"
              tone="accent"
            />
            <Button variant="secondary" size="sm" disabled={!detail} onClick={handleOpenVictoryCard}>
              <Share2 className="h-3.5 w-3.5 text-gold" />
              Carte PNG
            </Button>
            <Button variant="ghost" size="sm" loading={loading} onClick={loadList}>
              <RefreshCw className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>
      </Card>

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-12">
        {/* Left: Match List */}
        <Card className="p-3 lg:col-span-4 space-y-2 max-h-[580px] overflow-y-auto">
          <div className="type-overline text-inkMuted px-1">
            Matchs enregistrés ({matches.length})
          </div>
          {matches.length === 0 ? (
            <div className="rounded-inner border border-dashed border-white/10 p-6 text-center text-xs text-inkMuted">
              Aucune donnée dans <span className="font-mono">logs/rounds.jsonl</span> ou{" "}
              <span className="font-mono">logs/flight_recorder/</span> pour le moment.
            </div>
          ) : (
            <div className="space-y-1.5">
              {matches.map((m) => {
                const isSel = m.match_id === selectedId;
                const pCls =
                  m.final_place === 1
                    ? "border-gold/40 bg-gold/15 text-gold"
                    : m.final_place === 2
                    ? "border-accent/40 bg-accent/15 text-accent"
                    : m.final_place === 3
                    ? "border-statusWarn/35 bg-statusWarn/15 text-statusWarn"
                    : m.final_place === 4
                    ? "border-statusErr/35 bg-statusErr/15 text-statusErr"
                    : "border-white/10 bg-white/5 text-inkMuted";
                return (
                  <button
                    key={m.match_id}
                    type="button"
                    onClick={() => setSelectedId(m.match_id)}
                    className={`press-tactile w-full rounded-inner border p-2.5 text-left transition-colors ${
                      isSel
                        ? "border-accent/55 bg-accent/10"
                        : "border-white/[0.06] bg-canvas/55 hover:bg-white/5"
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${pCls}`}>
                        {m.final_place ? `#${m.final_place}` : `${m.rounds_count} rounds`}
                      </span>
                      <span className="font-mono text-[10px] text-inkMuted">{m.timestamp}</span>
                    </div>
                    <div className="mt-1 flex items-center justify-between text-xs">
                      <span className="font-medium text-ink truncate">
                        {m.modifier.replace(/_/g, " ")}
                      </span>
                      <div className="flex items-center gap-1.5 text-[10px] font-mono text-inkMuted shrink-0">
                        {m.has_flight_frames && (
                          <span className="inline-flex items-center gap-0.5 text-accent">
                            <Film className="h-3 w-3" />
                            {m.frame_count}
                          </span>
                        )}
                        {m.anomaly_total > 0 && (
                          <span className="inline-flex items-center gap-0.5 text-statusWarn">
                            <AlertTriangle className="h-3 w-3" />
                            {m.anomaly_total}
                          </span>
                        )}
                      </div>
                    </div>
                  </button>
                );
              })}
            </div>
          )}
        </Card>

        {/* Right: Round Autopsy OR Visual Replay Studio */}
        <Card className="p-4 lg:col-span-8 space-y-3">
          {!detail ? (
            <div className="flex h-64 items-center justify-center text-xs text-inkMuted">
              Sélectionne un match à gauche pour inspecter ses décisions et captures.
            </div>
          ) : subTab === "rounds" ? (
            <>
              {/* Round Stepper Pills */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] pb-3">
                <div className="flex flex-wrap items-center gap-1.5">
                  {detail.rounds.map((r, idx) => {
                    const active = idx === roundIdx;
                    const dot =
                      r.result === "win"
                        ? "bg-statusOk"
                        : r.result === "loss"
                        ? "bg-statusErr"
                        : "bg-inkMuted";
                    return (
                      <button
                        key={`${r.round}-${idx}`}
                        type="button"
                        onClick={() => setRoundIdx(idx)}
                        className={`press-tactile inline-flex items-center gap-1.5 rounded-inner border px-2.5 py-1 text-xs font-mono ${
                          active
                            ? "border-accent/55 bg-accent/15 text-accent font-semibold"
                            : "border-white/10 bg-canvas text-inkMuted hover:text-ink"
                        }`}
                      >
                        <span className={`h-1.5 w-1.5 rounded-full ${dot}`} />
                        R{r.round}
                        {r.hp_delta !== null && r.hp_delta !== 0 && (
                          <span className="text-[10px] opacity-80">
                            {r.hp_delta > 0 ? `+${r.hp_delta}` : r.hp_delta}
                          </span>
                        )}
                      </button>
                    );
                  })}
                </div>

                {activeRound && (
                  <Button
                    variant="primary"
                    size="sm"
                    onClick={() => onSendToLab(buildLabSeedFromRound(detail, activeRound))}
                  >
                    <Swords className="h-3.5 w-3.5" />
                    Tester ce round dans le Labo 2D
                    <ArrowRight className="h-3.5 w-3.5" />
                  </Button>
                )}
              </div>

              {activeRound ? (
                <div className="space-y-3">
                  {/* Round KPIs */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
                    <div className="rounded-inner border border-white/10 bg-canvas/70 p-2.5">
                      <div className="text-[10px] text-inkMuted">Points de vie</div>
                      <div className="mt-0.5 flex items-center gap-1 font-mono font-semibold text-ink">
                        <Heart className="h-3.5 w-3.5 text-statusErr" />
                        {activeRound.hp_start ?? "?"} → {activeRound.hp_end ?? "?"} PV
                      </div>
                    </div>
                    <div className="rounded-inner border border-white/10 bg-canvas/70 p-2.5">
                      <div className="text-[10px] text-inkMuted">Élixir pic → fin</div>
                      <div className="mt-0.5 flex items-center gap-1 font-mono font-semibold text-ink">
                        <Zap className="h-3.5 w-3.5 text-gold" />
                        {activeRound.elixir_peak ?? "?"} → {activeRound.elixir_end ?? "?"}
                      </div>
                    </div>
                    <div className="rounded-inner border border-white/10 bg-canvas/70 p-2.5">
                      <div className="text-[10px] text-inkMuted">Achats / Ventes</div>
                      <div className="mt-0.5 font-mono font-semibold text-ink">
                        +{activeRound.buys.length} / -{activeRound.sells.length}
                      </div>
                    </div>
                    <div className="rounded-inner border border-white/10 bg-canvas/70 p-2.5">
                      <div className="text-[10px] text-inkMuted">PV Lobby (4J)</div>
                      <div className="mt-0.5 font-mono text-ink">
                        {activeRound.all_hps.length > 0 ? activeRound.all_hps.join(" · ") : "—"}
                      </div>
                    </div>
                  </div>

                  {/* Synergies & Deployed Units */}
                  <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                    <span className="text-inkMuted">Synergies :</span>
                    {activeRound.active_synergies.map((s) => (
                      <span
                        key={s}
                        className="rounded-md border border-accent/35 bg-accent/10 px-2 py-0.5 font-mono text-[10px] text-accent"
                      >
                        {s}
                      </span>
                    ))}
                    {activeRound.active_synergies.length === 0 && (
                      <span className="text-inkMuted">Aucune</span>
                    )}
                  </div>

                  {/* Decision Trace Table */}
                  <div className="space-y-1.5">
                    <div className="type-overline text-inkMuted">
                      Trace des décisions Shop ({activeRound.decision_trace.length} étapes)
                    </div>
                    <div className="max-h-64 overflow-y-auto divide-y divide-white/[0.06] rounded-inner border border-white/10 bg-canvas/65">
                      {activeRound.decision_trace.length === 0 ? (
                        <div className="p-4 text-center text-xs text-inkMuted">
                          Aucune trace détaillée pour ce round.
                        </div>
                      ) : (
                        activeRound.decision_trace.map((st, idx) => (
                          <div
                            key={idx}
                            className="flex flex-wrap items-center justify-between gap-2 px-3 py-2 text-xs"
                          >
                            <div className="flex flex-wrap items-center gap-1.5">
                              <span className="rounded bg-white/5 px-1.5 py-0.5 font-mono text-[10px] text-gold">
                                {st.elixir}⚡
                              </span>
                              {st.shop.map(([nm, cost, isM], ci) => {
                                const picked = st.choice === nm;
                                return (
                                  <span
                                    key={ci}
                                    className={`rounded border px-1.5 py-0.5 font-mono text-[10px] ${
                                      picked
                                        ? "border-statusOk/50 bg-statusOk/15 text-statusOk font-semibold"
                                        : isM
                                        ? "border-gold/40 bg-gold/10 text-gold"
                                        : "border-white/10 bg-surface text-inkMuted"
                                    }`}
                                  >
                                    {nm}({cost}){isM ? "↑" : ""}
                                  </span>
                                );
                              })}
                            </div>
                            <span
                              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 font-mono text-[10px] ${
                                st.choice
                                  ? "bg-accent/15 text-accent"
                                  : "bg-white/5 text-inkMuted"
                              }`}
                            >
                              {st.choice ? (
                                <>
                                  <CheckCircle2 className="h-3 w-3" />
                                  {st.choice} · {st.tag}
                                </>
                              ) : (
                                `HOLD · ${st.tag}`
                              )}
                            </span>
                          </div>
                        ))
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-8 text-center text-xs text-inkMuted">
                  Aucun round enregistré dans <span className="font-mono">rounds.jsonl</span> pour
                  ce match (consulte l'onglet Replay Visuel).
                </div>
              )}
            </>
          ) : (
            /* Replay Studio Visuel (JPEG FlightRecorder intact + Calque SVG interactif) */
            <div className="space-y-3">
              {detail.frames.length === 0 ? (
                <div className="py-12 text-center text-xs text-inkMuted">
                  Aucune capture <span className="font-mono">FlightRecorder</span> disponible pour
                  ce match.
                </div>
              ) : (
                <>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1">
                      {detail.frames.map((f, idx) => (
                        <button
                          key={f.filename}
                          type="button"
                          onClick={() => setFrameIdx(idx)}
                          className={`press-tactile rounded-md border px-2 py-1 font-mono text-[10px] ${
                            idx === frameIdx
                              ? "border-accent/55 bg-accent/15 text-accent font-semibold"
                              : f.tag !== "start" && f.tag !== "end"
                              ? "border-statusWarn/35 bg-statusWarn/10 text-statusWarn"
                              : "border-white/10 bg-canvas text-inkMuted hover:text-ink"
                          }`}
                        >
                          R{f.round} · {f.tag}
                        </button>
                      ))}
                    </div>

                    <Button
                      variant="secondary"
                      size="sm"
                      onClick={() => setShowSvgOverlay((v) => !v)}
                    >
                      {showSvgOverlay ? <Eye className="h-3.5 w-3.5 text-accent" /> : <EyeOff className="h-3.5 w-3.5" />}
                      Calque SVG {showSvgOverlay ? "ON" : "OFF"}
                    </Button>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-start">
                    <div className="md:col-span-6 flex justify-center">
                      <div className="relative w-[252px] aspect-[9/16] overflow-hidden rounded-2xl border border-white/15 bg-canvas">
                        {frameSrc ? (
                          <img
                            src={frameSrc}
                            alt={activeFrame?.filename || "Frame"}
                            className="h-full w-full object-contain"
                          />
                        ) : (
                          <div className="flex h-full items-center justify-center text-xs text-inkMuted">
                            Chargement capture...
                          </div>
                        )}

                        {/* Interactive SVG Tactical Overlay from events.jsonl */}
                        {showSvgOverlay && overlayNodes.length > 0 && (
                          <svg
                            viewBox="0 0 900 1600"
                            className="pointer-events-none absolute inset-0 h-full w-full"
                          >
                            {overlayNodes.map((n, i) => {
                              const cx = 180 + n.col * 135 + ((n.row & 1) === 1 ? 32 : 0);
                              const cy = 690 + n.row * 105;
                              const role = TROOP_MAP[n.name]?.role ?? "mid";
                              const badBack = role === "back" && n.row <= 1;
                              const stroke = badBack
                                ? "#FF453A"
                                : role === "front"
                                ? "#30D158"
                                : role === "back"
                                ? "#32ADE6"
                                : "#F5C249";
                              return (
                                <g key={i}>
                                  <circle
                                    cx={cx}
                                    cy={cy}
                                    r={38}
                                    fill={stroke}
                                    fillOpacity="0.16"
                                    stroke={stroke}
                                    strokeWidth="5"
                                  />
                                  <rect
                                    x={cx - 64}
                                    y={cy + 36}
                                    width="128"
                                    height="32"
                                    rx="8"
                                    fill="#090B0E"
                                    fillOpacity="0.82"
                                  />
                                  <text
                                    x={cx}
                                    y={cy + 58}
                                    fill="#F5F7FA"
                                    fontSize="20"
                                    fontWeight="700"
                                    textAnchor="middle"
                                    fontFamily="Segoe UI, sans-serif"
                                  >
                                    {n.name.slice(0, 8)} {n.star}★
                                  </text>
                                </g>
                              );
                            })}
                          </svg>
                        )}
                      </div>
                    </div>

                    <div className="md:col-span-6 space-y-2.5 text-xs">
                      <div className="rounded-inner border border-white/10 bg-canvas/70 p-3 space-y-1.5">
                        <div className="font-mono font-semibold text-ink">
                          {activeFrame?.filename}
                        </div>
                        <div className="text-inkMuted">
                          Round {activeFrame?.round} · Tag :{" "}
                          <span className="text-accent font-medium">{activeFrame?.tag}</span>
                          {activeFrame?.elixir != null ? ` · Élixir ${activeFrame.elixir}` : ""}
                        </div>
                        {activeFrame?.note && (
                          <div className="rounded-md border border-accent/25 bg-accent/10 px-2 py-1 text-[11px] text-ink">
                            {activeFrame.note}
                          </div>
                        )}
                      </div>

                      <div className="rounded-inner border border-white/10 bg-canvas/70 p-3 space-y-1.5">
                        <div className="type-overline text-inkMuted">
                          Unités détectées ({overlayNodes.length})
                        </div>
                        <div className="flex flex-wrap gap-1.5">
                          {overlayNodes.map((n, i) => (
                            <span
                              key={i}
                              className="rounded-md border border-white/10 bg-surface px-2 py-0.5 font-mono text-[10px] text-ink"
                            >
                              {n.name} {n.star}★ ({n.row},{n.col})
                              {n.conf ? ` · ${Math.round(n.conf * 100)}%` : ""}
                            </span>
                          ))}
                        </div>
                      </div>
                    </div>
                  </div>
                </>
              )}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
