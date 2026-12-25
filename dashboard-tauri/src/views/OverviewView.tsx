import { useEffect, useState } from "react";
import {
  Play,
  Pause,
  Square,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  SearchCheck,
} from "lucide-react";
import type {
  AuditReport,
  BotConfig,
  BotStatusPayload,
  LogEntry,
  MatchRecord,
  PrereqItem,
} from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";
import { StatusBadge } from "../components/StatusBadge";

interface OverviewViewProps {
  status: BotStatusPayload;
  config: BotConfig;
  prereqs: PrereqItem[];
  history: MatchRecord[];
  logs: LogEntry[];
  busy: boolean;
  errorBanner: string | null;
  auditReport: AuditReport | null;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onRefreshPrereqs: () => void;
  onRunAudit: () => void;
}

function formatDuration(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function computeStats(history: MatchRecord[]) {
  const n = history.length;
  if (n === 0) {
    return { played: 0, top2Pct: 0, top1Pct: 0, streak: 0, estTrophies: 0 };
  }
  const top2 = history.filter((m) => m.place <= 2).length;
  const top1 = history.filter((m) => m.place === 1).length;
  let streak = 0;
  for (const m of history) {
    if (m.place <= 2) streak += 1;
    else break;
  }
  const trophyMap: Record<number, number> = { 1: 30, 2: 15, 3: -10, 4: -30 };
  const estTrophies = history.reduce((acc, m) => acc + (trophyMap[m.place] ?? 0), 0);
  return {
    played: n,
    top2Pct: Math.round((top2 / n) * 100),
    top1Pct: Math.round((top1 / n) * 100),
    streak,
    estTrophies,
  };
}

export function OverviewView({
  status,
  config,
  prereqs,
  history,
  logs,
  busy,
  errorBanner,
  auditReport,
  onStart,
  onPause,
  onResume,
  onStop,
  onRefreshPrereqs,
  onRunAudit,
}: OverviewViewProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (status.state !== "running" && status.state !== "paused") return;
    const t = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [status.state]);

  const stats = computeStats(history);
  const elapsed =
    status.started_at_ms && (status.state === "running" || status.state === "paused")
      ? formatDuration(nowMs - status.started_at_ms)
      : "00:00";

  const isRunning = status.state === "running";
  const isPaused = status.state === "paused";
  const isActive = isRunning || isPaused;

  const recentFeed = logs.slice(-10).reverse();
  const missingCritical = prereqs.some((p) => !p.optional && !p.ok);

  return (
    <div className="space-y-4">
      {/* Primary Control Bar (< 1s readability) */}
      <Card className="p-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1">
            <div className="flex items-center gap-3">
              <StatusBadge state={status.state} />
              <span className="text-xs font-mono text-inkMuted">
                {config.planner} · {config.transport} ·{" "}
                {config.default_matches === 0 ? "infini" : `${config.default_matches} matchs`}
              </span>
            </div>
            <p className="text-sm text-ink">{status.message}</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {!isActive ? (
              <Button
                variant="primary"
                size="lg"
                disabled={busy}
                onClick={onStart}
                className="min-w-[132px]"
              >
                <Play className="h-4 w-4 fill-current" />
                Démarrer
              </Button>
            ) : isPaused ? (
              <Button variant="primary" size="lg" disabled={busy} onClick={onResume}>
                <Play className="h-4 w-4 fill-current" />
                Reprendre
              </Button>
            ) : (
              <Button variant="warn" size="lg" disabled={busy} onClick={onPause}>
                <Pause className="h-4 w-4" />
                Pause
              </Button>
            )}

            <Button variant="danger" size="lg" disabled={busy || !isActive} onClick={onStop}>
              <Square className="h-3.5 w-3.5 fill-current" />
              Stop
            </Button>

            <Button variant="secondary" size="lg" disabled={busy} onClick={onRunAudit}>
              <SearchCheck className="h-4 w-4" />
              Auto-Audit
            </Button>
          </div>
        </div>

        {errorBanner && (
          <div className="mt-3 flex items-center gap-2 rounded-md border border-statusErr/40 bg-statusErr/10 px-3 py-2 text-xs text-statusErr">
            <XCircle className="h-4 w-4 shrink-0" />
            <span>{errorBanner}</span>
          </div>
        )}
      </Card>

      {/* 5 Compact KPI Cards */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-5">
        <Card className="p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-inkMuted">Parties</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">{stats.played}</div>
          <div className="mt-0.5 text-xs text-inkMuted">Top 1 : {stats.top1Pct}%</div>
        </Card>

        <Card className="p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-inkMuted">Winrate Top 2</div>
          <div
            className={`mt-1 text-2xl font-semibold tabular-nums ${
              stats.top2Pct >= 60 ? "text-statusOk" : stats.top2Pct >= 40 ? "text-accent" : "text-ink"
            }`}
          >
            {stats.top2Pct}%
          </div>
          <div className="mt-0.5 text-xs text-inkMuted">Objectif ≥ 60%</div>
        </Card>

        <Card className="p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-inkMuted">Série Top 2</div>
          <div className="mt-1 text-2xl font-semibold text-ink tabular-nums">{stats.streak}</div>
          <div className="mt-0.5 text-xs text-inkMuted">Consécutives</div>
        </Card>

        <Card className="p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-inkMuted">Session</div>
          <div className="mt-1 text-2xl font-semibold text-ink font-mono tabular-nums">{elapsed}</div>
          <div className="mt-0.5 text-xs text-inkMuted">
            {status.pid ? `PID ${status.pid}` : "Inactif"}
          </div>
        </Card>

        <Card className="p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-inkMuted">Trophées est.</div>
          <div
            className={`mt-1 text-2xl font-semibold tabular-nums ${
              stats.estTrophies > 0
                ? "text-statusOk"
                : stats.estTrophies < 0
                ? "text-statusErr"
                : "text-ink"
            }`}
          >
            {stats.estTrophies > 0 ? `+${stats.estTrophies}` : stats.estTrophies}
          </div>
          <div className="mt-0.5 text-xs text-inkMuted">Sur l'historique chargé</div>
        </Card>
      </div>

      {/* 2-Column Grid: Prerequisites + Activity Feed */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card className="p-4 lg:col-span-5">
          <div className="flex items-center justify-between mb-3">
            <div>
              <h2 className="text-sm font-semibold text-ink">Connexion & Prérequis</h2>
              <p className="text-xs text-inkMuted">Jeu ouvert en espagnol sur « Batalla »</p>
            </div>
            <Button variant="ghost" size="sm" onClick={onRefreshPrereqs}>
              <RefreshCw className="h-3.5 w-3.5" />
              Vérifier
            </Button>
          </div>

          <div className="divide-y divide-borderSubtle/70">
            {prereqs.map((item) => (
              <div key={item.id} className="flex items-start justify-between gap-3 py-2">
                <div className="flex items-start gap-2.5">
                  {item.ok ? (
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-statusOk" />
                  ) : item.optional ? (
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-statusWarn" />
                  ) : (
                    <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-statusErr" />
                  )}
                  <div>
                    <div className="text-xs font-medium text-ink">{item.label}</div>
                    <div className="text-[11px] text-inkMuted">{item.detail}</div>
                  </div>
                </div>
              </div>
            ))}
          </div>

          {missingCritical && (
            <div className="mt-3 rounded-md border border-statusWarn/35 bg-statusWarn/10 px-2.5 py-2 text-[11px] text-statusWarn">
              Un prérequis critique manque (ADB/USB ou script). Vérifie le câble et le débogage USB.
            </div>
          )}

          {auditReport?.kpis && (
            <div className="mt-3 rounded-md border border-borderSubtle bg-canvas p-2.5 text-xs">
              <div className="flex items-center justify-between font-medium text-ink">
                <span>Dernier Auto-Audit ({auditReport.kpis.matches_audited ?? 0} matchs)</span>
                <span className="font-mono text-[11px] text-accent">
                  P0={auditReport.kpis.counts_by_severity?.P0 ?? 0} · P1=
                  {auditReport.kpis.counts_by_severity?.P1 ?? 0}
                </span>
              </div>
              {auditReport.findings && auditReport.findings.length > 0 && (
                <div className="mt-1 truncate text-[11px] text-inkMuted">
                  Top : [{auditReport.findings[0].severity}] {auditReport.findings[0].code} —{" "}
                  {auditReport.findings[0].detail}
                </div>
              )}
            </div>
          )}
        </Card>

        <Card className="p-4 lg:col-span-7 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-ink">Activité récente</h2>
            <span className="text-[11px] font-mono text-inkMuted tabular-nums">
              {logs.length} lignes
            </span>
          </div>

          {recentFeed.length === 0 ? (
            <div className="flex flex-1 items-center justify-center rounded-md border border-dashed border-borderSubtle py-10 text-xs text-inkMuted">
              Aucune activité pour le moment. Clique sur « Démarrer » pour lancer une session.
            </div>
          ) : (
            <div className="space-y-1.5 font-mono text-xs overflow-y-auto max-h-[290px] pr-1">
              {recentFeed.map((entry) => (
                <div
                  key={entry.id}
                  className="flex items-start gap-2 rounded bg-canvas/80 px-2.5 py-1.5 border border-borderSubtle/50"
                >
                  <span className="shrink-0 text-inkMuted tabular-nums">{entry.ts}</span>
                  <span
                    className={`shrink-0 rounded px-1 text-[10px] font-semibold ${
                      entry.level === "ERROR"
                        ? "bg-statusErr/20 text-statusErr"
                        : entry.level === "WARN"
                        ? "bg-statusWarn/20 text-statusWarn"
                        : "bg-accent/15 text-accent"
                    }`}
                  >
                    {entry.tag}
                  </span>
                  <span className="text-ink/90 break-all">{entry.message}</span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
