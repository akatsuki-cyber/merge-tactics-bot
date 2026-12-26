import { useMemo, useState } from "react";
import { motion } from "motion/react";
import { RefreshCw, Search, X, Trophy, Star, Clock, Target } from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  ReferenceLine,
} from "recharts";
import type { MatchRecord } from "../lib/types";
import { SPRING_FLUID } from "../lib/motion";
import {
  Button,
  Card,
  InsetGroup,
  SegmentedControl,
  type SegmentOption,
} from "../components/ui/Primitives";

interface HistoryViewProps {
  history: MatchRecord[];
  onRefresh: () => Promise<void>;
}

type PlaceFilter = "all" | "top1" | "top2" | "bottom";

const PLACE_OPTIONS: Array<SegmentOption<PlaceFilter>> = [
  { value: "all", label: "Tous" },
  { value: "top1", label: "Top 1" },
  { value: "top2", label: "Top 2" },
  { value: "bottom", label: "#3–#4" },
];

function formatDur(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${String(s).padStart(2, "0")}s` : `${s}s`;
}

function formatModifier(raw: string): string {
  if (!raw || raw === "none") return "Aucun";
  return raw
    .split("_")
    .filter(Boolean)
    .map((w, i) => (i === 0 ? w.charAt(0).toUpperCase() + w.slice(1) : w))
    .join(" ");
}

interface ChartPoint {
  label: string;
  place: number;
  winrate: number;
  mod: string;
  round: string;
  duration_s: number;
}

function CustomTooltip({
  active,
  payload,
}: {
  active?: boolean;
  payload?: Array<{ payload: ChartPoint }>;
}) {
  if (!active || !payload || payload.length === 0) return null;
  const pt = payload[0].payload;
  const placeColor =
    pt.place === 1
      ? "text-gold"
      : pt.place === 2
      ? "text-accent"
      : pt.place === 3
      ? "text-statusWarn"
      : "text-statusErr";
  return (
    <div className="material-popover rounded-xl px-3 py-2 text-xs space-y-1">
      <div className="flex items-center justify-between gap-4">
        <span className="font-mono font-semibold text-ink">Partie {pt.label}</span>
        <span className={`font-mono font-semibold ${placeColor}`}>#{pt.place}/4</span>
      </div>
      <div className="flex items-center justify-between gap-4 text-inkMuted">
        <span>Top 2 cumulé</span>
        <span className="font-mono font-semibold text-accent">{pt.winrate}%</span>
      </div>
      <div className="border-t border-white/10 pt-1 text-[11px] text-inkMuted">
        <div>{formatModifier(pt.mod)}</div>
        <div className="font-mono">
          {pt.round} · {formatDur(pt.duration_s)}
        </div>
      </div>
    </div>
  );
}

export function HistoryView({ history, onRefresh }: HistoryViewProps) {
  const [placeFilter, setPlaceFilter] = useState<PlaceFilter>("all");
  const [query, setQuery] = useState("");
  const [refreshing, setRefreshing] = useState(false);

  const summary = useMemo(() => {
    const completed = history.filter((m) => m.place >= 1 && m.place <= 4);
    const n = completed.length;
    if (n === 0) {
      return {
        n: 0,
        top1: 0,
        top2: 0,
        p3: 0,
        p4: 0,
        top2Pct: 0,
        top1Pct: 0,
        avgPlace: 0,
        avgDur: 0,
        total3s: 0,
        avg3s: 0,
      };
    }
    const p1 = completed.filter((m) => m.place === 1).length;
    const p2 = completed.filter((m) => m.place === 2).length;
    const p3 = completed.filter((m) => m.place === 3).length;
    const p4 = completed.filter((m) => m.place === 4).length;
    const avgPlace = completed.reduce((a, m) => a + m.place, 0) / n;
    const avgDur = Math.round(completed.reduce((a, m) => a + m.duration_s, 0) / n);
    const total3s = completed.reduce((a, m) => a + m.stars_3, 0);
    return {
      n,
      top1: p1,
      top2: p2,
      p3,
      p4,
      top2Pct: Math.round(((p1 + p2) / n) * 100),
      top1Pct: Math.round((p1 / n) * 100),
      avgPlace,
      avgDur,
      total3s,
      avg3s: total3s / n,
    };
  }, [history]);

  const chartData = useMemo<ChartPoint[]>(() => {
    const chrono = history.filter((m) => m.place >= 1 && m.place <= 4).reverse();
    let top2Acc = 0;
    return chrono.map((m, idx) => {
      if (m.place <= 2) top2Acc += 1;
      return {
        label: `#${idx + 1}`,
        place: m.place,
        winrate: Math.round((top2Acc / (idx + 1)) * 100),
        mod: m.modifier,
        round: m.round,
        duration_s: m.duration_s,
      };
    });
  }, [history]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return history.filter((m) => {
      if (placeFilter === "top1" && m.place !== 1) return false;
      if (placeFilter === "top2" && (m.place < 1 || m.place > 2)) return false;
      if (placeFilter === "bottom" && (m.place < 3 || m.place > 4)) return false;
      if (q) {
        const hay = `${m.modifier} ${formatModifier(m.modifier)} ${m.synergies.join(" ")} ${m.round} ${m.timestamp}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
  }, [history, placeFilter, query]);

  const placeStyle = (place: number) => {
    if (place === 0) return "border-white/15 bg-white/5 text-inkMuted";
    if (place === 1) return "border-gold/40 bg-gold/15 text-gold";
    if (place === 2) return "border-accent/40 bg-accent/15 text-accent";
    if (place === 3) return "border-statusWarn/35 bg-statusWarn/10 text-statusWarn";
    return "border-statusErr/35 bg-statusErr/10 text-statusErr";
  };

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefresh();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Unified 4-KPI Summary Ribbon */}
      {summary.n > 0 && (
        <InsetGroup className="grid grid-cols-2 divide-y lg:grid-cols-4 lg:divide-y-0 lg:divide-x divide-white/[0.06]">
          <div className="p-3.5">
            <div className="flex items-center justify-between">
              <span className="type-overline text-inkMuted">Winrate Top 2</span>
              <Trophy className="h-3.5 w-3.5 text-accent" />
            </div>
            <div
              className={`type-kpi mt-1 ${
                summary.top2Pct >= 60 ? "text-statusOk" : "text-accent"
              }`}
            >
              {summary.top2Pct}%
            </div>
            <div className="type-caption mt-0.5 text-inkMuted tabular-nums">
              Top 1 : {summary.top1Pct}% ({summary.top1}/{summary.n})
            </div>
          </div>

          <div className="p-3.5">
            <div className="flex items-center justify-between">
              <span className="type-overline text-inkMuted">Place moyenne</span>
              <Target className="h-3.5 w-3.5 text-inkMuted" />
            </div>
            <div
              className={`type-kpi mt-1 font-mono ${
                summary.avgPlace <= 2.2
                  ? "text-statusOk"
                  : summary.avgPlace <= 2.6
                  ? "text-accent"
                  : "text-statusWarn"
              }`}
            >
              #{summary.avgPlace.toFixed(2)}
            </div>
            <div className="type-caption mt-0.5 text-inkMuted">Objectif ≤ #2.20</div>
          </div>

          <div className="p-3.5">
            <div className="flex items-center justify-between">
              <span className="type-overline text-inkMuted">Durée moyenne</span>
              <Clock className="h-3.5 w-3.5 text-inkMuted" />
            </div>
            <div className="type-kpi mt-1 font-mono text-ink">
              {formatDur(summary.avgDur)}
            </div>
            <div className="type-caption mt-0.5 text-inkMuted">Par partie terminée</div>
          </div>

          <div className="p-3.5">
            <div className="flex items-center justify-between">
              <span className="type-overline text-inkMuted">Unités 3★ / match</span>
              <Star className="h-3.5 w-3.5 text-gold" />
            </div>
            <div className="type-kpi mt-1 font-mono text-gold">
              {summary.avg3s.toFixed(1)}
            </div>
            <div className="type-caption mt-0.5 text-inkMuted tabular-nums">
              Total : {summary.total3s} unités 3★
            </div>
          </div>
        </InsetGroup>
      )}

      {/* Chart + Animated Placement Distribution */}
      <Card className="p-4 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="type-section text-ink">Évolution du Winrate Top 2 (%)</h2>
            <p className="type-caption text-inkMuted">
              Progression cumulée sur les {history.length} dernières parties (logs/matches.log)
            </p>
          </div>
          <Button variant="secondary" size="sm" disabled={refreshing} onClick={handleRefresh}>
            <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin text-accent" : ""}`} />
            Actualiser
          </Button>
        </div>

        {summary.n > 0 && (
          <div className="space-y-1.5">
            <div className="flex h-2 w-full overflow-hidden rounded-full bg-white/10">
              {summary.top1 > 0 && (
                <motion.div
                  initial={false}
                  animate={{ width: `${(summary.top1 / summary.n) * 100}%` }}
                  transition={SPRING_FLUID}
                  title={`#1 : ${summary.top1}`}
                  className="bg-gold"
                />
              )}
              {summary.top2 > 0 && (
                <motion.div
                  initial={false}
                  animate={{ width: `${(summary.top2 / summary.n) * 100}%` }}
                  transition={SPRING_FLUID}
                  title={`#2 : ${summary.top2}`}
                  className="bg-accent"
                />
              )}
              {summary.p3 > 0 && (
                <motion.div
                  initial={false}
                  animate={{ width: `${(summary.p3 / summary.n) * 100}%` }}
                  transition={SPRING_FLUID}
                  title={`#3 : ${summary.p3}`}
                  className="bg-statusWarn"
                />
              )}
              {summary.p4 > 0 && (
                <motion.div
                  initial={false}
                  animate={{ width: `${(summary.p4 / summary.n) * 100}%` }}
                  transition={SPRING_FLUID}
                  title={`#4 : ${summary.p4}`}
                  className="bg-statusErr"
                />
              )}
            </div>
            <div className="flex flex-wrap items-center gap-4 text-[11px] font-mono text-inkMuted tabular-nums">
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-gold" />
                #1 : {summary.top1}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-accent" />
                #2 : {summary.top2}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-statusWarn" />
                #3 : {summary.p3}
              </span>
              <span className="inline-flex items-center gap-1.5">
                <span className="h-2 w-2 rounded-full bg-statusErr" />
                #4 : {summary.p4}
              </span>
            </div>
          </div>
        )}

        {chartData.length < 2 ? (
          <div className="flex h-44 items-center justify-center rounded-inner border border-dashed border-white/10 text-xs text-inkMuted">
            Pas assez de parties pour tracer une courbe (minimum 2 matchs enregistrés).
          </div>
        ) : (
          <div className="h-48 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 10, right: 14, left: -18, bottom: 0 }}>
                <defs>
                  <linearGradient id="winrateFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#32ADE6" stopOpacity={0.28} />
                    <stop offset="100%" stopColor="#32ADE6" stopOpacity={0.01} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="rgba(255,255,255,0.06)" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="label"
                  stroke="#989EA9"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  domain={[0, 100]}
                  stroke="#989EA9"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                  tickFormatter={(v) => `${v}%`}
                />
                <ReferenceLine
                  y={60}
                  stroke="#30D158"
                  strokeOpacity={0.55}
                  strokeDasharray="4 4"
                  label={{
                    value: "Objectif 60%",
                    position: "insideTopRight",
                    fill: "#30D158",
                    fontSize: 10,
                  }}
                />
                <Tooltip content={<CustomTooltip />} />
                <Area
                  type="monotone"
                  dataKey="winrate"
                  name="Top 2 %"
                  stroke="#32ADE6"
                  strokeWidth={2}
                  activeDot={{ r: 4, fill: "#32ADE6", stroke: "#0B0C0F", strokeWidth: 2 }}
                  fill="url(#winrateFill)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      {/* Filterable Matches Table */}
      <Card className="overflow-hidden">
        <div className="border-b border-white/[0.06] px-4 py-3 flex flex-wrap items-center justify-between gap-2.5">
          <div className="flex items-center gap-2">
            <h2 className="type-section text-ink">Parties récentes</h2>
            <span className="rounded-md bg-white/5 border border-white/10 px-1.5 py-0.5 font-mono text-[10px] text-inkMuted tabular-nums">
              {filtered.length} / {history.length}
            </span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <SegmentedControl
              options={PLACE_OPTIONS}
              value={placeFilter}
              onChange={setPlaceFilter}
              layoutId="history-place-filter"
              tone="accent"
              size="xs"
            />

            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 -translate-y-1/2 h-3.5 w-3.5 text-inkMuted" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Modificateur ou synergie..."
                className="h-7 w-48 rounded-[8px] border border-white/15 bg-canvas/90 pl-8 pr-6 text-xs text-ink placeholder:text-inkMuted/60 focus:border-accent focus:outline-none"
              />
              {query && (
                <button
                  type="button"
                  onClick={() => setQuery("")}
                  aria-label="Effacer"
                  className="absolute right-1.5 top-1/2 -translate-y-1/2 text-inkMuted hover:text-ink"
                >
                  <X className="h-3 w-3" />
                </button>
              )}
            </div>
          </div>
        </div>

        {filtered.length === 0 ? (
          <div className="p-8 text-center text-xs text-inkMuted">
            {history.length === 0
              ? "Aucune partie enregistrée dans logs/matches.log."
              : "Aucune partie ne correspond au filtre actuel."}
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-white/[0.06] bg-white/[0.02] type-overline text-inkMuted">
                <tr>
                  <th className="px-4 py-2.5 font-medium">Date</th>
                  <th className="px-4 py-2.5 font-medium">Place</th>
                  <th className="px-4 py-2.5 font-medium">Round</th>
                  <th className="px-4 py-2.5 font-medium">Durée</th>
                  <th className="px-4 py-2.5 font-medium">Étoiles</th>
                  <th className="px-4 py-2.5 font-medium">Modificateur</th>
                  <th className="px-4 py-2.5 font-medium">Synergies</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-white/[0.06]">
                {filtered.map((m) => (
                  <tr key={m.id} className="hover:bg-white/[0.03] transition-colors">
                    <td className="px-4 py-2.5 font-mono text-inkMuted whitespace-nowrap tabular-nums">
                      {m.timestamp}
                    </td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`inline-flex rounded-md border px-2 py-0.5 font-mono text-[11px] font-semibold ${placeStyle(
                          m.place
                        )}`}
                      >
                        {m.place >= 1 && m.place <= 4 ? `#${m.place}/4` : "Interrompu"}
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-ink whitespace-nowrap">{m.round}</td>
                    <td className="px-4 py-2.5 font-mono text-inkMuted whitespace-nowrap tabular-nums">
                      {formatDur(m.duration_s)}
                    </td>
                    <td className="px-4 py-2.5 whitespace-nowrap">
                      <div className="inline-flex items-center gap-1.5 font-mono text-[11px] tabular-nums">
                        <span className="text-inkMuted">{m.stars_2plus}× 2★+</span>
                        {m.stars_3 > 0 && (
                          <span className="rounded border border-gold/35 bg-gold/10 px-1.5 py-0 text-[10px] font-semibold text-gold">
                            {m.stars_3}× 3★
                          </span>
                        )}
                      </div>
                    </td>
                    <td title={m.modifier} className="px-4 py-2.5 text-ink whitespace-nowrap">
                      {formatModifier(m.modifier)}
                    </td>
                    <td className="px-4 py-2.5" title={m.synergies.join(", ")}>
                      {m.synergies.length === 0 ? (
                        <span className="text-inkMuted">—</span>
                      ) : (
                        <div className="flex flex-wrap items-center gap-1">
                          {m.synergies.slice(0, 3).map((syn) => (
                            <span
                              key={syn}
                              className="rounded border border-white/10 bg-white/[0.03] px-1.5 py-0.5 font-mono text-[10px] text-ink/90"
                            >
                              {syn}
                            </span>
                          ))}
                          {m.synergies.length > 3 && (
                            <span className="rounded bg-white/10 px-1.5 py-0.5 font-mono text-[10px] text-inkMuted">
                              +{m.synergies.length - 3}
                            </span>
                          )}
                        </div>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>
    </div>
  );
}
