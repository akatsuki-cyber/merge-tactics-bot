import { useMemo } from "react";
import { RefreshCw } from "lucide-react";
import {
  ResponsiveContainer,
  AreaChart,
  Area,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from "recharts";
import type { MatchRecord } from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";

interface HistoryViewProps {
  history: MatchRecord[];
  onRefresh: () => void;
}

export function HistoryView({ history, onRefresh }: HistoryViewProps) {
  const chartData = useMemo(() => {
    const chrono = [...history].reverse();
    let top2Acc = 0;
    return chrono.map((m, idx) => {
      if (m.place <= 2) top2Acc += 1;
      return {
        label: `#${idx + 1}`,
        place: m.place,
        winrate: Math.round((top2Acc / (idx + 1)) * 100),
        mod: m.modifier,
      };
    });
  }, [history]);

  const placeStyle = (place: number) => {
    if (place === 1) return "border-statusOk/40 bg-statusOk/15 text-statusOk";
    if (place === 2) return "border-accent/40 bg-accent/15 text-accent";
    if (place === 3) return "border-statusWarn/40 bg-statusWarn/15 text-statusWarn";
    return "border-statusErr/40 bg-statusErr/15 text-statusErr";
  };

  return (
    <div className="space-y-4">
      <Card className="p-4">
        <div className="flex items-center justify-between mb-3">
          <div>
            <h2 className="text-sm font-semibold text-ink">Évolution du Winrate Top 2 (%)</h2>
            <p className="text-xs text-inkMuted">
              Progression cumulée sur les {history.length} dernières parties (logs/matches.log)
            </p>
          </div>
          <Button variant="secondary" size="sm" onClick={onRefresh}>
            <RefreshCw className="h-3.5 w-3.5" />
            Actualiser
          </Button>
        </div>

        {chartData.length < 2 ? (
          <div className="flex h-44 items-center justify-center rounded-md border border-dashed border-borderSubtle text-xs text-inkMuted">
            Pas assez de parties pour tracer une courbe (minimum 2 matchs enregistrés).
          </div>
        ) : (
          <div className="h-48 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={chartData} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
                <defs>
                  <linearGradient id="winrateFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#38BDF8" stopOpacity={0.28} />
                    <stop offset="100%" stopColor="#38BDF8" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid stroke="#262F3F" strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="label" stroke="#8B949E" fontSize={11} tickLine={false} axisLine={false} />
                <YAxis
                  domain={[0, 100]}
                  stroke="#8B949E"
                  fontSize={11}
                  tickLine={false}
                  axisLine={false}
                  tickFormatter={(v) => `${v}%`}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#151A22",
                    borderColor: "#262F3F",
                    borderRadius: 6,
                    fontSize: 12,
                    color: "#E6EDF3",
                  }}
                />
                <Area
                  type="monotone"
                  dataKey="winrate"
                  name="Top 2 %"
                  stroke="#38BDF8"
                  strokeWidth={2}
                  fill="url(#winrateFill)"
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        )}
      </Card>

      <Card className="overflow-hidden">
        <div className="border-b border-borderSubtle px-4 py-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-ink">Parties récentes</h2>
          <span className="text-xs text-inkMuted tabular-nums">{history.length} entrées</span>
        </div>

        {history.length === 0 ? (
          <div className="p-8 text-center text-xs text-inkMuted">
            Aucune partie enregistrée dans logs/matches.log.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-borderSubtle bg-canvas/60 text-[11px] uppercase tracking-wider text-inkMuted">
                <tr>
                  <th className="px-4 py-2.5">Date</th>
                  <th className="px-4 py-2.5">Place</th>
                  <th className="px-4 py-2.5">Round</th>
                  <th className="px-4 py-2.5">Durée</th>
                  <th className="px-4 py-2.5">2★ / 3★</th>
                  <th className="px-4 py-2.5">Modificateur</th>
                  <th className="px-4 py-2.5">Synergies</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-borderSubtle/60">
                {history.map((m) => (
                  <tr key={m.id} className="hover:bg-surfaceHover/50 transition-colors">
                    <td className="px-4 py-2.5 font-mono text-inkMuted tabular-nums">{m.timestamp}</td>
                    <td className="px-4 py-2.5">
                      <span
                        className={`inline-flex rounded border px-2 py-0.5 font-mono text-[11px] font-semibold ${placeStyle(
                          m.place
                        )}`}
                      >
                        #{m.place}/4
                      </span>
                    </td>
                    <td className="px-4 py-2.5 font-mono text-ink">{m.round}</td>
                    <td className="px-4 py-2.5 font-mono text-inkMuted tabular-nums">{m.duration_s}s</td>
                    <td className="px-4 py-2.5 font-mono text-ink tabular-nums">
                      {m.stars_2plus} / {m.stars_3}
                    </td>
                    <td className="px-4 py-2.5 text-ink">{m.modifier}</td>
                    <td className="px-4 py-2.5 text-inkMuted truncate max-w-[240px]">
                      {m.synergies.length > 0 ? m.synergies.slice(0, 4).join(", ") : "—"}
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
