import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Play,
  Pause,
  Square,
  RefreshCw,
  CheckCircle2,
  AlertTriangle,
  XCircle,
  SearchCheck,
  Heart,
  MonitorCheck,
  ArrowUpRight,
  Trophy,
  Award,
  Flame,
  Clock,
  TrendingUp,
} from "lucide-react";
import type {
  AuditReport,
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BusyAction,
  LogEntry,
  MatchRecord,
  NavTab,
  PrereqItem,
} from "../lib/types";
import { SPRING_FLUID } from "../lib/motion";
import {
  Button,
  Card,
  InsetGroup,
  SegmentedControl,
  type SegmentOption,
} from "../components/ui/Primitives";
import { StatusBadge } from "../components/StatusBadge";

interface OverviewViewProps {
  status: BotStatusPayload;
  progress: BotProgressPayload | null;
  config: BotConfig;
  prereqs: PrereqItem[];
  history: MatchRecord[];
  logs: LogEntry[];
  busyAction: BusyAction;
  errorBanner: string | null;
  auditReport: AuditReport | null;
  onMatchesChange: (n: number) => void;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onRefreshPrereqs: () => Promise<void>;
  onResetScreen: () => void;
  onRunAudit: () => void;
  onNavigate: (tab: NavTab) => void;
}

const QUICK_MATCHES: Array<SegmentOption<number>> = [
  { label: "1", value: 1 },
  { label: "3", value: 3 },
  { label: "5", value: 5 },
  { label: "10", value: 10 },
  { label: "∞", value: 0 },
];

function formatDuration(ms: number): string {
  const totalSec = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(totalSec / 3600);
  const m = Math.floor((totalSec % 3600) / 60);
  const s = totalSec % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function friendlyPhase(phase: string): string {
  switch (phase) {
    case "deploy":
      return "Achats & placement";
    case "battle":
      return "Combat en cours";
    case "paused":
      return "En pause";
    case "starting":
      return "Initialisation écran...";
    default:
      return "Recherche de partie...";
  }
}

function computeStats(history: MatchRecord[]) {
  const completed = history.filter((m) => m.place >= 1 && m.place <= 4);
  const n = completed.length;
  if (n === 0) {
    return {
      played: 0,
      top2Pct: 0,
      top1Pct: 0,
      avgPlace: null as number | null,
      streak: 0,
      estTrophies: 0,
    };
  }
  const top2 = completed.filter((m) => m.place <= 2).length;
  const top1 = completed.filter((m) => m.place === 1).length;
  const avgPlace = completed.reduce((acc, m) => acc + m.place, 0) / n;
  let streak = 0;
  for (const m of completed) {
    if (m.place <= 2) streak += 1;
    else break;
  }
  // Matches official Merge Tactics trophy deltas (core/icm.py & utils/stats_report.py)
  const trophyMap: Record<number, number> = { 1: 30, 2: 15, 3: -10, 4: -25 };
  const estTrophies = completed.reduce((acc, m) => acc + (trophyMap[m.place] ?? 0), 0);
  return {
    played: n,
    top2Pct: Math.round((top2 / n) * 100),
    top1Pct: Math.round((top1 / n) * 100),
    avgPlace,
    streak,
    estTrophies,
  };
}

export function OverviewView({
  status,
  progress,
  config,
  prereqs,
  history,
  logs,
  busyAction,
  errorBanner,
  auditReport,
  onMatchesChange,
  onStart,
  onPause,
  onResume,
  onStop,
  onRefreshPrereqs,
  onResetScreen,
  onRunAudit,
  onNavigate,
}: OverviewViewProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [refreshing, setRefreshing] = useState(false);

  useEffect(() => {
    if (status.state !== "running") return;
    setNowMs(Date.now());
    const t = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(t);
  }, [status.state]);

  const stats = computeStats(history);
  const isRunning = status.state === "running";
  const isPaused = status.state === "paused";
  const isActive = isRunning || isPaused;
  const isBusy = busyAction !== null;

  const elapsed =
    status.started_at_ms && isActive ? formatDuration(nowMs - status.started_at_ms) : "00:00";

  const recentFeed = logs.slice(-12).reverse();
  const missingCritical = prereqs.some((p) => !p.optional && !p.ok);
  const deviceReady = Boolean(prereqs.find((p) => p.id === "adb")?.ok);

  const liveMatchTotal = progress?.match_total || config.default_matches;
  const liveMatchCur = progress?.match_current || 0;
  const progressPct =
    liveMatchTotal > 0 ? Math.min(100, Math.round((liveMatchCur / liveMatchTotal) * 100)) : 0;

  const heroCls = isRunning
    ? "border-statusOk/35 bg-[radial-gradient(40rem_14rem_at_10%_0%,rgba(48,209,88,0.08),transparent_65%)]"
    : isPaused
    ? "border-statusWarn/35 bg-[radial-gradient(40rem_14rem_at_10%_0%,rgba(255,159,10,0.08),transparent_65%)]"
    : status.state === "error"
    ? "border-statusErr/40 bg-[radial-gradient(40rem_14rem_at_10%_0%,rgba(255,69,58,0.08),transparent_65%)]"
    : "";

  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      await onRefreshPrereqs();
    } finally {
      setRefreshing(false);
    }
  };

  return (
    <div className="space-y-4">
      {/* Primary Control Bar */}
      <Card className={`p-4 transition-colors duration-300 ${heroCls}`}>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1.5">
            <div className="flex flex-wrap items-center gap-2.5">
              <StatusBadge state={status.state} stoppedLabel="Arrêté" />
              <span className="rounded-md border border-white/10 bg-white/[0.04] px-2 py-0.5 font-mono text-[11px] text-inkMuted">
                {config.planner} · {config.transport}
              </span>
              <SegmentedControl
                options={QUICK_MATCHES}
                value={config.default_matches}
                onChange={onMatchesChange}
                layoutId="overview-match-presets"
                disabled={isActive}
                tone="accent"
                size="xs"
              />
            </div>
            <p className="text-sm text-ink">{status.message}</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {!isActive ? (
              <Button
                variant="primary"
                size="lg"
                loading={busyAction === "start"}
                disabled={isBusy}
                onClick={onStart}
                className="min-w-[132px]"
              >
                {busyAction !== "start" && <Play className="h-4 w-4 fill-current" />}
                {busyAction === "start" ? "Lancement..." : "Démarrer"}
              </Button>
            ) : isPaused ? (
              <Button
                variant="primary"
                size="lg"
                loading={busyAction === "resume"}
                disabled={isBusy}
                onClick={onResume}
              >
                {busyAction !== "resume" && <Play className="h-4 w-4 fill-current" />}
                Reprendre
              </Button>
            ) : (
              <Button
                variant="warn"
                size="lg"
                loading={busyAction === "pause"}
                disabled={isBusy}
                onClick={onPause}
              >
                {busyAction !== "pause" && <Pause className="h-4 w-4" />}
                Pause
              </Button>
            )}

            <Button
              variant="danger"
              size="lg"
              loading={busyAction === "stop"}
              disabled={isBusy || !isActive}
              onClick={onStop}
            >
              {busyAction !== "stop" && <Square className="h-3.5 w-3.5 fill-current" />}
              {busyAction === "stop" ? "Arrêt..." : "Stop"}
            </Button>

            <Button
              variant="secondary"
              size="lg"
              loading={busyAction === "audit"}
              disabled={isBusy}
              onClick={onRunAudit}
              title="Exécute utils/auto_audit.py --last 5 --sync-bugs"
            >
              {busyAction !== "audit" && <SearchCheck className="h-4 w-4 text-accent" />}
              {busyAction === "audit" ? "Audit..." : "Auto-Audit"}
            </Button>
          </div>
        </div>

        {/* Fluid Live Telemetry Bar */}
        <AnimatePresence initial={false}>
          {isActive && (
            <motion.div
              key="overview-live"
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={SPRING_FLUID}
              className="overflow-hidden"
            >
              <div className="mt-3.5 rounded-inner border border-white/10 bg-canvas/85 px-3.5 py-2.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className={`font-semibold ${isPaused ? "text-statusWarn" : "text-accent"}`}>
                      {isPaused
                        ? `En pause — ${friendlyPhase(progress?.phase || "starting")}`
                        : friendlyPhase(progress?.phase || "starting")}
                    </span>
                    {progress && progress.round > 0 && (
                      <span className="rounded-md border border-white/10 bg-surface px-2 py-0.5 font-mono text-[11px] text-ink tabular-nums">
                        R{progress.round}
                      </span>
                    )}
                    {progress?.hp !== null && progress?.hp !== undefined && (
                      <span className="inline-flex items-center gap-1 rounded-md border border-white/10 bg-surface px-2 py-0.5 font-mono text-[11px] text-ink tabular-nums">
                        <Heart className="h-3 w-3 text-statusErr fill-statusErr/30" />
                        {progress.hp} PV
                      </span>
                    )}
                  </div>
                  <span className="font-mono text-[11px] text-inkMuted tabular-nums">
                    {liveMatchTotal > 0
                      ? `Match ${Math.max(1, liveMatchCur)} / ${liveMatchTotal}`
                      : liveMatchCur > 0
                      ? `Match ${liveMatchCur} · ∞`
                      : "Mode infini"}
                  </span>
                </div>
                {liveMatchTotal > 0 && (
                  <div className="relative h-1.5 w-full overflow-hidden rounded-full bg-surfaceElevated">
                    <motion.div
                      initial={false}
                      animate={{ width: `${Math.max(6, progressPct)}%` }}
                      transition={SPRING_FLUID}
                      className={`relative h-full overflow-hidden rounded-full ${
                        isPaused ? "bg-statusWarn" : "bg-accent"
                      }`}
                    >
                      {isRunning && (
                        <span className="absolute inset-0 bg-gradient-to-r from-transparent via-white/35 to-transparent animate-shimmer" />
                      )}
                    </motion.div>
                  </div>
                )}
              </div>
            </motion.div>
          )}
        </AnimatePresence>

        {errorBanner && (
          <div className="mt-3 flex items-center gap-2 rounded-inner border border-statusErr/40 bg-statusErr/15 px-3 py-2 text-xs text-statusErr">
            <XCircle className="h-4 w-4 shrink-0" />
            <span>{errorBanner}</span>
          </div>
        )}
      </Card>

      {/* Unified 5-KPI Ribbon (InsetGroup — calm hairline dividers) */}
      <InsetGroup className="grid grid-cols-2 divide-y lg:grid-cols-5 lg:divide-y-0 lg:divide-x divide-white/[0.06]">
        <div className="p-3.5">
          <div className="flex items-center justify-between">
            <span className="type-overline text-inkMuted">Parties</span>
            <Trophy className="h-3.5 w-3.5 text-inkMuted/70" />
          </div>
          <div className="type-kpi mt-1 text-ink">{stats.played}</div>
          <div className="type-caption mt-0.5 text-inkMuted tabular-nums">
            Top 1 : {stats.top1Pct}%
            {stats.avgPlace !== null && ` · Moy. #${stats.avgPlace.toFixed(1)}`}
          </div>
        </div>

        <div className="p-3.5">
          <div className="flex items-center justify-between">
            <span className="type-overline text-inkMuted">Winrate Top 2</span>
            <Award
              className={`h-3.5 w-3.5 ${stats.top2Pct >= 60 ? "text-statusOk" : "text-accent"}`}
            />
          </div>
          <div
            className={`type-kpi mt-1 ${
              stats.top2Pct >= 60 ? "text-statusOk" : stats.top2Pct >= 40 ? "text-accent" : "text-ink"
            }`}
          >
            {stats.top2Pct}%
          </div>
          <div className="mt-1.5 flex items-center gap-2">
            <div className="h-1 flex-1 overflow-hidden rounded-full bg-white/10">
              <motion.div
                initial={false}
                animate={{ width: `${stats.top2Pct}%` }}
                transition={SPRING_FLUID}
                className={`h-full rounded-full ${
                  stats.top2Pct >= 60 ? "bg-statusOk" : "bg-accent"
                }`}
              />
            </div>
            <span className="text-[10px] text-inkMuted shrink-0">cible 60%</span>
          </div>
        </div>

        <div className="p-3.5">
          <div className="flex items-center justify-between">
            <span className="type-overline text-inkMuted">Série Top 2</span>
            <Flame
              className={`h-3.5 w-3.5 ${stats.streak > 0 ? "text-statusOk" : "text-inkMuted/70"}`}
            />
          </div>
          <div
            className={`type-kpi mt-1 ${stats.streak > 0 ? "text-statusOk" : "text-ink"}`}
          >
            {stats.streak}
          </div>
          <div className="type-caption mt-0.5 text-inkMuted">Consécutives</div>
        </div>

        <div className="p-3.5">
          <div className="flex items-center justify-between">
            <span className="type-overline text-inkMuted">Session</span>
            <Clock className="h-3.5 w-3.5 text-inkMuted/70" />
          </div>
          <div
            className={`type-kpi mt-1 font-mono ${isPaused ? "text-statusWarn" : "text-ink"}`}
          >
            {elapsed}
          </div>
          <div className="type-caption mt-0.5 text-inkMuted font-mono">
            {status.pid ? `PID ${status.pid}` : "Inactif"}
          </div>
        </div>

        <div className="p-3.5 col-span-2 lg:col-span-1">
          <div className="flex items-center justify-between">
            <span className="type-overline text-inkMuted">Trophées est.</span>
            <TrendingUp
              className={`h-3.5 w-3.5 ${
                stats.estTrophies > 0
                  ? "text-statusOk"
                  : stats.estTrophies < 0
                  ? "text-statusErr"
                  : "text-inkMuted/70"
              }`}
            />
          </div>
          <div
            className={`type-kpi mt-1 ${
              stats.estTrophies > 0
                ? "text-statusOk"
                : stats.estTrophies < 0
                ? "text-statusErr"
                : "text-ink"
            }`}
          >
            {stats.estTrophies > 0 ? `+${stats.estTrophies}` : stats.estTrophies}
          </div>
          <div className="type-caption mt-0.5 text-inkMuted">Historique chargé</div>
        </div>
      </InsetGroup>

      {/* 2-Column Grid: Prerequisites + Activity Feed */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        <Card className="p-4 lg:col-span-5 flex flex-col">
          <div className="flex items-center justify-between gap-2 mb-3">
            <div>
              <h2 className="type-section text-ink">Connexion & Prérequis</h2>
              <p className="type-caption text-inkMuted">Jeu ouvert en espagnol sur « Batalla »</p>
            </div>
            <div className="flex items-center gap-1">
              <Button
                variant="ghost"
                size="sm"
                loading={busyAction === "reset"}
                disabled={isActive || !deviceReady || isBusy}
                onClick={onResetScreen}
                title="Exécuter adb shell wm size reset"
              >
                {busyAction !== "reset" && <MonitorCheck className="h-3.5 w-3.5" />}
                Écran
              </Button>
              <Button variant="ghost" size="sm" disabled={refreshing} onClick={handleRefresh}>
                <RefreshCw className={`h-3.5 w-3.5 ${refreshing ? "animate-spin text-accent" : ""}`} />
                Vérifier
              </Button>
            </div>
          </div>

          <div className="divide-y divide-white/[0.06]">
            {prereqs.map((item) => (
              <div key={item.id} className="flex items-start justify-between gap-3 py-2">
                <div className="flex items-start gap-2.5 min-w-0">
                  {item.ok ? (
                    <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-statusOk" />
                  ) : item.optional ? (
                    <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-statusWarn" />
                  ) : (
                    <XCircle className="mt-0.5 h-4 w-4 shrink-0 text-statusErr" />
                  )}
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-ink">{item.label}</div>
                    <div className="type-caption text-inkMuted truncate">{item.detail}</div>
                  </div>
                </div>
                <span
                  className={`shrink-0 rounded-md px-1.5 py-0.5 text-[10px] font-mono ${
                    item.ok
                      ? "bg-statusOk/15 text-statusOk"
                      : item.optional
                      ? "bg-statusWarn/15 text-statusWarn"
                      : "bg-statusErr/15 text-statusErr"
                  }`}
                >
                  {item.ok ? "OK" : item.optional ? "OPT" : "REQ"}
                </span>
              </div>
            ))}
          </div>

          {missingCritical && (
            <div className="mt-3 rounded-inner border border-statusWarn/35 bg-statusWarn/10 px-3 py-2 text-[11px] text-statusWarn">
              Un prérequis critique manque (ADB/USB ou script). Vérifie le câble et le débogage USB.
            </div>
          )}

          <AnimatePresence initial={false}>
            {auditReport?.kpis && (
              <motion.div
                key="audit-summary"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={SPRING_FLUID}
                className="overflow-hidden"
              >
                <div className="mt-3 rounded-inner border border-accent/30 bg-canvas/85 p-3 text-xs space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-ink">
                      Auto-Audit ({auditReport.kpis.matches_audited ?? 0} matchs)
                    </span>
                    <div className="flex items-center gap-1.5 font-mono text-[10px]">
                      <span className="rounded bg-statusErr/15 px-1.5 py-0.5 text-statusErr">
                        P0:{auditReport.kpis.counts_by_severity?.P0 ?? 0}
                      </span>
                      <span className="rounded bg-statusWarn/15 px-1.5 py-0.5 text-statusWarn">
                        P1:{auditReport.kpis.counts_by_severity?.P1 ?? 0}
                      </span>
                      <span className="rounded bg-white/5 px-1.5 py-0.5 text-inkMuted">
                        P2:{auditReport.kpis.counts_by_severity?.P2 ?? 0}
                      </span>
                    </div>
                  </div>

                  {(auditReport.kpis.zero_tap_rate !== undefined ||
                    auditReport.kpis.avg_place !== undefined) && (
                    <div className="flex flex-wrap items-center gap-3 text-[11px] text-inkMuted font-mono">
                      {auditReport.kpis.avg_place != null && (
                        <span>Place moy. #{auditReport.kpis.avg_place.toFixed(2)}</span>
                      )}
                      {auditReport.kpis.zero_tap_rate != null && (
                        <span>0-tap {Math.round(auditReport.kpis.zero_tap_rate * 100)}%</span>
                      )}
                    </div>
                  )}

                  {auditReport.findings && auditReport.findings.length > 0 && (
                    <div className="space-y-1 max-h-24 overflow-y-auto pr-1">
                      {auditReport.findings.slice(0, 4).map((f, i) => (
                        <div
                          key={`${f.match_id}-${f.code}-${i}`}
                          className="flex items-start gap-1.5 text-[11px] text-inkMuted"
                        >
                          <span
                            className={`shrink-0 rounded px-1 font-mono text-[10px] font-semibold ${
                              f.severity === "P0"
                                ? "bg-statusErr/20 text-statusErr"
                                : f.severity === "P1"
                                ? "bg-statusWarn/20 text-statusWarn"
                                : "bg-white/10 text-inkMuted"
                            }`}
                          >
                            {f.severity}
                          </span>
                          <span className="truncate text-ink/90">
                            <strong className="font-mono text-[10px]">{f.code}</strong> — {f.detail}
                          </span>
                        </div>
                      ))}
                    </div>
                  )}

                  <button
                    type="button"
                    onClick={() => onNavigate("bugs")}
                    className="press-tactile inline-flex items-center gap-1 text-[11px] font-medium text-accent hover:underline"
                  >
                    Ouvrir Historique Bugs
                    <ArrowUpRight className="h-3 w-3" />
                  </button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </Card>

        <Card className="p-4 lg:col-span-7 flex flex-col">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2">
              <h2 className="type-section text-ink">Activité récente</h2>
              <span className="rounded-md bg-white/5 border border-white/10 px-1.5 py-0.5 font-mono text-[10px] text-inkMuted tabular-nums">
                {logs.length} lignes
              </span>
            </div>
            <button
              type="button"
              onClick={() => onNavigate("console")}
              className="press-tactile inline-flex items-center gap-1 text-xs font-medium text-accent hover:underline"
            >
              Console complète
              <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>

          {recentFeed.length === 0 ? (
            <div className="flex flex-1 items-center justify-center rounded-inner border border-dashed border-white/10 py-10 text-xs text-inkMuted">
              Aucune activité pour le moment. Clique sur « Démarrer » pour lancer une session.
            </div>
          ) : (
            <div className="scroll-edge-y space-y-1 font-mono text-xs overflow-y-auto max-h-[300px] py-1 pr-1">
              {recentFeed.map((entry) => (
                <div
                  key={entry.id}
                  className={`flex items-start gap-2 rounded-lg px-2.5 py-1.5 border ${
                    entry.level === "ERROR"
                      ? "bg-statusErr/10 border-statusErr/30"
                      : entry.level === "WARN"
                      ? "bg-statusWarn/10 border-statusWarn/25"
                      : "bg-canvas/70 border-white/[0.06]"
                  }`}
                >
                  <span className="shrink-0 text-inkMuted tabular-nums">{entry.ts}</span>
                  <span
                    className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                      entry.level === "ERROR"
                        ? "bg-statusErr/20 text-statusErr"
                        : entry.level === "WARN"
                        ? "bg-statusWarn/20 text-statusWarn"
                        : "bg-accent/15 text-accent"
                    }`}
                  >
                    {entry.tag}
                  </span>
                  <span className="text-ink/90 break-all leading-relaxed">{entry.message}</span>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
}
