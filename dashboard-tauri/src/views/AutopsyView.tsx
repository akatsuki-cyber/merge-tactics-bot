import { useEffect, useState } from "react";
import {
  FileSearch,
  Swords,
  Share2,
  RefreshCw,
  Heart,
  Zap,
  AlertTriangle,
  CheckCircle2,
  ArrowRight,
  ArrowUp,
  PauseCircle,
} from "lucide-react";
import type {
  AppLanguage,
  AutopsyMatchDetail,
  AutopsyMatchSummary,
  AutopsyRoundRecord,
  LabUnit,
} from "../lib/types";
import type { CombatLabSeed } from "./CombatLabView";
import type { VictoryCardInput } from "../lib/victoryCard";
import {
  TROOP_MAP,
  WIKI_MOD_MAP,
  WIKI_RULER_MAP,
  WIKI_TRAIT_MAP,
  WIKI_TROOP_MAP,
  localizeModifierName,
  localizedWikiName,
} from "../lib/season12";
import { apiGetAutopsyMatch, apiListAutopsyMatches } from "../lib/tauri";
import { Button, Card } from "../components/ui/Primitives";

interface AutopsyViewProps {
  language?: AppLanguage;
  onSendToLab: (seed: CombatLabSeed) => void;
  onShareCard: (card: VictoryCardInput) => void;
  onNotify: (tone: "ok" | "info" | "error", text: string) => void;
}

const SIMULATABLE_COMBAT_MODS = new Set([
  "bebida_monstruosa",
  "ultimo_esfuerzo",
  "cursed_tile",
  "invisibility_tile",
  "trait_dummy",
  "tile_training",
]);

function copiesToStar(cnt: number): number {
  if (cnt >= 8) return 4;
  if (cnt >= 4) return 3;
  if (cnt >= 2) return 2;
  return 1;
}

function costBadgeCls(cost: number): string {
  if (cost >= 5) return "bg-amber-400 text-slate-950";
  if (cost === 4) return "bg-purple-500 text-white";
  if (cost === 3) return "bg-sky-500 text-white";
  if (cost === 2) return "bg-emerald-500 text-slate-950";
  return "bg-slate-600 text-white";
}

function starBadgeCls(star: number): string {
  if (star >= 4) return "bg-sky-100 text-slate-900 border-white/80";
  if (star === 3) return "bg-amber-400 text-slate-950 border-amber-200";
  if (star === 2) return "bg-slate-200 text-slate-900 border-white/60";
  return "bg-amber-800/95 text-amber-100 border-amber-600/70";
}

function parseSynergyToken(raw: string): { trait: string; count: number } {
  const m = raw.trim().match(/^([a-zA-Z0-9_ -]+?)\s*\((\d+)\)$/);
  if (m) {
    return { trait: m[1].trim().toLowerCase().replace(/\s+/g, "_"), count: Number(m[2]) };
  }
  return { trait: raw.trim().toLowerCase().replace(/\s+/g, "_"), count: 2 };
}

function localizeDecisionTag(tag: string | undefined, lang: AppLanguage): string {
  const k = (tag || "").trim().toLowerCase();
  const frMap: Record<string, string> = {
    merge: "Fusion",
    merge_3star: "Fusion 3★",
    merge_4star: "Fusion 4★",
    unconditional_3star: "Fusion 3★",
    synergy: "Synergie",
    plan_new: "Recrutement",
    buy: "Achat",
    cycle: "Cycle",
    pair: "Paire",
    carry: "Carry",
    deny: "Blocage",
    bellman_hold: "Éco / Attente",
    hold: "Attente",
    save: "Économie",
    eco: "Économie",
  };
  const enMap: Record<string, string> = {
    merge: "Merge",
    merge_3star: "3★ Merge",
    merge_4star: "4★ Merge",
    unconditional_3star: "3★ Merge",
    synergy: "Synergy",
    plan_new: "Recruit",
    buy: "Buy",
    cycle: "Cycle",
    pair: "Pair",
    carry: "Carry",
    deny: "Deny",
    bellman_hold: "Eco / Hold",
    hold: "Hold",
    save: "Save",
    eco: "Eco",
  };
  const dict = lang === "fr" ? frMap : enMap;
  if (dict[k]) return dict[k];
  if (k.includes("merge")) return lang === "fr" ? "Fusion" : "Merge";
  if (k.includes("hold") || k.includes("save") || k.includes("eco")) {
    return lang === "fr" ? "Éco / Attente" : "Eco / Hold";
  }
  if (k.includes("syn")) return lang === "fr" ? "Synergie" : "Synergy";
  return k ? k.replace(/_/g, " ") : lang === "fr" ? "Action" : "Action";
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

  const combatMod = SIMULATABLE_COMBAT_MODS.has(round.modifier) ? round.modifier : "none";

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

export function AutopsyView({
  language = "fr",
  onSendToLab,
  onShareCard,
  onNotify,
}: AutopsyViewProps) {
  const [matches, setMatches] = useState<AutopsyMatchSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<AutopsyMatchDetail | null>(null);
  const [roundIdx, setRoundIdx] = useState<number>(0);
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
      })
      .catch((e) => alive && onNotify("error", String(e)))
      .finally(() => alive && setLoading(false));
    return () => {
      alive = false;
    };
  }, [selectedId, onNotify]);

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

  const deployedUnits: Array<{ name: string; star: number }> = activeRound
    ? Object.values(activeRound.board_map || {}).length > 0
      ? Object.values(activeRound.board_map || {}).map((name) => ({
          name,
          star: copiesToStar(activeRound.copies?.[name] ?? 1),
        }))
      : Object.entries(activeRound.copies || {})
          .slice(0, 7)
          .map(([name, cnt]) => ({ name, star: copiesToStar(cnt) }))
    : [];

  return (
    <div className="mx-auto max-w-6xl space-y-3">
      {/* Clean Header Toolbar */}
      <Card className="p-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <FileSearch className="h-4 w-4 text-accent" />
            <span className="text-sm font-semibold text-ink">
              {language === "fr" ? "Autopsie des Décisions" : "Decision Autopsy"}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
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
        {/* Left: Recorded Match List with Visual Ruler & Modifier */}
        <Card className="p-3 lg:col-span-4 space-y-2 max-h-[600px] overflow-y-auto">
          <div className="type-overline text-inkMuted px-1">
            {language === "fr"
              ? `Matchs enregistrés (${matches.length})`
              : `Recorded Matches (${matches.length})`}
          </div>
          {matches.length === 0 ? (
            <div className="rounded-inner border border-dashed border-white/10 p-6 text-center text-xs text-inkMuted">
              Aucune donnée dans <span className="font-mono">logs/rounds.jsonl</span> pour le moment.
            </div>
          ) : (
            <div className="space-y-1.5">
              {matches.map((m) => {
                const isSel = m.match_id === selectedId;
                const rulerMeta = WIKI_RULER_MAP[m.ruler];
                const modMeta = WIKI_MOD_MAP[m.modifier];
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
                    className={`press-tactile flex w-full items-center gap-2.5 rounded-inner border p-2.5 text-left transition-colors ${
                      isSel
                        ? "border-accent/55 bg-accent/10"
                        : "border-white/[0.06] bg-canvas/55 hover:bg-white/5"
                    }`}
                  >
                    {rulerMeta?.image && (
                      <img
                        src={rulerMeta.image}
                        alt=""
                        decoding="sync"
                        title={localizedWikiName(rulerMeta, language, m.ruler)}
                        className="h-9 w-9 shrink-0 rounded-lg border border-white/15 object-cover"
                      />
                    )}
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-semibold ${pCls}`}>
                          {m.final_place ? `#${m.final_place}` : `${m.rounds_count} rounds`}
                        </span>
                        <span className="font-mono text-[10px] text-inkMuted">{m.timestamp}</span>
                      </div>
                      <div className="mt-1 flex items-center justify-between gap-2 text-xs">
                        <span className="inline-flex items-center gap-1.5 font-medium text-ink truncate">
                          {modMeta?.image && (
                            <img
                              src={modMeta.image}
                              alt=""
                              decoding="sync"
                              className="h-4 w-4 shrink-0 rounded object-contain"
                            />
                          )}
                          <span className="truncate">
                            {localizeModifierName(m.modifier, language)}
                          </span>
                        </span>
                        {m.anomaly_total > 0 && (
                          <span className="inline-flex shrink-0 items-center gap-0.5 font-mono text-[10px] text-statusWarn">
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

        {/* Right: Visual Round Autopsy */}
        <Card className="p-4 lg:col-span-8 space-y-3">
          {!detail ? (
            <div className="flex h-64 items-center justify-center text-xs text-inkMuted">
              Sélectionne un match à gauche pour inspecter ses décisions.
            </div>
          ) : (
            <>
              {/* Round Stepper Pills + Send to Lab */}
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
                <div className="space-y-3.5">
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

                  {/* Visual Team Roster + Visual Trait Synergy Icons */}
                  <div className="flex flex-wrap items-center justify-between gap-3 rounded-inner border border-white/[0.07] bg-canvas/55 px-3 py-2">
                    {/* Deployed Units Portraits */}
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] text-inkMuted mr-0.5">
                        {language === "fr" ? "Équipe :" : "Board:"}
                      </span>
                      {deployedUnits.length > 0 ? (
                        deployedUnits.map((u, idx) => {
                          const meta = WIKI_TROOP_MAP[u.name];
                          const label = localizedWikiName(meta, language, u.name);
                          return (
                            <div
                              key={`${u.name}-${idx}`}
                              title={`${label} ${u.star}★`}
                              className="relative h-9 w-9 overflow-visible rounded-lg border border-white/15 bg-surface"
                            >
                              {meta?.image ? (
                                <img
                                  src={meta.image}
                                  alt=""
                                  decoding="sync"
                                  className="h-full w-full rounded-lg object-cover"
                                />
                              ) : (
                                <span className="flex h-full w-full items-center justify-center font-mono text-[9px] text-inkMuted">
                                  {u.name.slice(0, 3).toUpperCase()}
                                </span>
                              )}
                              <span
                                className={`pointer-events-none absolute -top-1.5 left-1/2 -translate-x-1/2 rounded-full border px-1 py-[0.5px] font-mono text-[7px] font-bold leading-none ${starBadgeCls(
                                  u.star
                                )}`}
                              >
                                {"★".repeat(u.star)}
                              </span>
                            </div>
                          );
                        })
                      ) : (
                        <span className="text-[11px] text-inkMuted">—</span>
                      )}
                    </div>

                    {/* Visual Synergy Icon Pills */}
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] text-inkMuted">
                        {language === "fr" ? "Synergies :" : "Synergies:"}
                      </span>
                      {activeRound.active_synergies.length === 0 ? (
                        <span className="text-[11px] text-inkMuted">
                          {language === "fr" ? "Aucune" : "None"}
                        </span>
                      ) : (
                        activeRound.active_synergies.map((raw) => {
                          const { trait, count } = parseSynergyToken(raw);
                          const tr = WIKI_TRAIT_MAP[trait];
                          const trName = localizedWikiName(tr, language, trait);
                          const tierCls =
                            count >= 6
                              ? "border-gold/60 bg-gold/20 text-gold"
                              : count >= 4
                              ? "border-accent/55 bg-accent/15 text-accent"
                              : "border-statusOk/45 bg-statusOk/15 text-statusOk";
                          return (
                            <span
                              key={raw}
                              title={`${trName} (${count})`}
                              className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 ${tierCls}`}
                            >
                              {tr?.image ? (
                                <img
                                  src={tr.image}
                                  alt=""
                                  decoding="sync"
                                  className="h-4 w-4 object-contain"
                                />
                              ) : (
                                <span className="text-[10px] font-medium">{trName}</span>
                              )}
                              <span className="font-mono text-[11px] font-bold leading-none tabular-nums">
                                {count}
                              </span>
                            </span>
                          );
                        })
                      )}
                    </div>
                  </div>

                  {/* Visual Shop Decision Trace (Card Portraits instead of English names) */}
                  <div className="space-y-1.5">
                    <div className="type-overline text-inkMuted">
                      {language === "fr"
                        ? `Trace des décisions Shop (${activeRound.decision_trace.length} étapes)`
                        : `Shop Decision Trace (${activeRound.decision_trace.length} steps)`}
                    </div>
                    <div className="max-h-[300px] overflow-y-auto divide-y divide-white/[0.06] rounded-inner border border-white/10 bg-canvas/65">
                      {activeRound.decision_trace.length === 0 ? (
                        <div className="p-4 text-center text-xs text-inkMuted">
                          Aucune trace détaillée pour ce round.
                        </div>
                      ) : (
                        activeRound.decision_trace.map((st, idx) => {
                          const chosenMeta = st.choice ? WIKI_TROOP_MAP[st.choice] : undefined;
                          const chosenName = st.choice
                            ? localizedWikiName(chosenMeta, language, st.choice)
                            : "";
                          const actionLabel = localizeDecisionTag(st.tag, language);

                          return (
                            <div
                              key={idx}
                              className="flex flex-wrap items-center justify-between gap-3 px-3 py-2"
                            >
                              <div className="flex items-center gap-2.5">
                                <span className="inline-flex w-11 shrink-0 items-center justify-center rounded-md border border-gold/25 bg-gold/10 py-1 font-mono text-[11px] font-semibold text-gold tabular-nums">
                                  {st.elixir}⚡
                                </span>

                                {/* Shop Cards as Real Portraits */}
                                <div className="flex items-center gap-2">
                                  {st.shop.map(([nm, cost, isM], ci) => {
                                    const picked = st.choice === nm;
                                    const meta = WIKI_TROOP_MAP[nm];
                                    const label = localizedWikiName(meta, language, nm);
                                    return (
                                      <div
                                        key={ci}
                                        title={`${label} (${cost}⚡)${
                                          isM
                                            ? language === "fr"
                                              ? " · Fusion disponible"
                                              : " · Merge available"
                                            : ""
                                        }${
                                          picked
                                            ? language === "fr"
                                              ? " · Achetée"
                                              : " · Bought"
                                            : ""
                                        }`}
                                        className={`relative h-11 w-11 shrink-0 overflow-hidden rounded-lg border-2 transition-all ${
                                          picked
                                            ? "border-statusOk ring-2 ring-statusOk/45 scale-[1.04] z-10"
                                            : isM
                                            ? "border-gold/70 opacity-90"
                                            : "border-white/15 opacity-60 hover:opacity-95"
                                        }`}
                                      >
                                        {meta?.image ? (
                                          <img
                                            src={meta.image}
                                            alt=""
                                            decoding="sync"
                                            className="h-full w-full object-cover"
                                          />
                                        ) : (
                                          <span className="flex h-full w-full items-center justify-center bg-surface font-mono text-[9px] text-inkMuted">
                                            {nm.slice(0, 3).toUpperCase()}
                                          </span>
                                        )}
                                        <span
                                          className={`absolute left-0.5 top-0.5 flex h-3.5 min-w-[13px] items-center justify-center rounded px-0.5 font-mono text-[8px] font-bold leading-none ${costBadgeCls(
                                            cost
                                          )}`}
                                        >
                                          {cost}
                                        </span>
                                        {isM && (
                                          <span className="absolute right-0.5 top-0.5 flex h-3.5 w-3.5 items-center justify-center rounded-full bg-gold text-slate-950 shadow">
                                            <ArrowUp className="h-2.5 w-2.5 stroke-[3]" />
                                          </span>
                                        )}
                                        {picked && (
                                          <span className="absolute bottom-0.5 right-0.5 flex h-4 w-4 items-center justify-center rounded-full bg-statusOk text-slate-950 shadow">
                                            <CheckCircle2 className="h-3 w-3 stroke-[2.5]" />
                                          </span>
                                        )}
                                      </div>
                                    );
                                  })}
                                </div>
                              </div>

                              {/* Chosen Action Visual Pill */}
                              {st.choice ? (
                                <div
                                  title={`${chosenName} · ${actionLabel}`}
                                  className="inline-flex items-center gap-2 rounded-full border border-statusOk/35 bg-statusOk/10 py-1 pl-1.5 pr-3 text-[11px] font-medium text-statusOk"
                                >
                                  {chosenMeta?.image ? (
                                    <img
                                      src={chosenMeta.image}
                                      alt=""
                                      decoding="sync"
                                      className="h-6 w-6 rounded-full border border-statusOk/50 object-cover"
                                    />
                                  ) : (
                                    <CheckCircle2 className="h-3.5 w-3.5" />
                                  )}
                                  <span>{actionLabel}</span>
                                </div>
                              ) : (
                                <div className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/5 px-2.5 py-1 text-[11px] font-medium text-inkMuted">
                                  <PauseCircle className="h-3.5 w-3.5" />
                                  <span>{actionLabel}</span>
                                </div>
                              )}
                            </div>
                          );
                        })
                      )}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="py-8 text-center text-xs text-inkMuted">
                  Aucun round enregistré dans <span className="font-mono">rounds.jsonl</span> pour
                  ce match.
                </div>
              )}
            </>
          )}
        </Card>
      </div>
    </div>
  );
}
