import { useCallback, useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Play,
  Pause,
  Square,
  RefreshCw,
  CheckCircle2,
  AlertCircle,
  Smartphone,
  Gamepad2,
  Sparkles,
  Trophy,
  Award,
  Flame,
  Lock,
  Minus,
  Plus,
  MonitorCheck,
  FolderSearch,
  FolderOpen,
  Heart,
  Star,
  Info,
  Battery,
  ShieldAlert,
  Crown,
  Moon,
  Wifi,
  LifeBuoy,
  Eye,
  Share2,
} from "lucide-react";
import type {
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BusyAction,
  DeviceInfo,
  DirtySession,
  MatchRecord,
  PrereqItem,
  RulerId,
} from "../lib/types";
import type { UIStrings } from "../lib/i18n";
import { RULER_CATALOG } from "../lib/rulers";
import { SPRING_FLUID } from "../lib/motion";
import {
  Button,
  Card,
  InsetGroup,
  Kbd,
  SegmentedControl,
  type SegmentOption,
} from "../components/ui/Primitives";
import { StatusBadge } from "../components/StatusBadge";

interface PlayerViewProps {
  status: BotStatusPayload;
  progress: BotProgressPayload | null;
  config: BotConfig;
  prereqs: PrereqItem[];
  devices: DeviceInfo[];
  dirtySession: DirtySession | null;
  history: MatchRecord[];
  busyAction: BusyAction;
  errorBanner: string | null;
  t: UIStrings;
  onMatchesChange: (n: number) => void;
  onRulerChange: (ruler: RulerId) => void;
  onToggleOvernight: (enabled: boolean) => void;
  onUpdateBotRoot: (path: string) => Promise<void>;
  onPickFolder: (currentPath?: string) => Promise<string | null>;
  onSelectDevice: (serial: string | null) => Promise<void>;
  onRecoverDirty: () => Promise<void>;
  onDismissDirty: () => Promise<void>;
  onOpenOnboarding: () => void;
  onExportSupport: () => Promise<void>;
  onStart: () => void;
  onStartCoach: () => void;
  onShareMatch: (m: MatchRecord) => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onRefreshPrereqs: () => Promise<void>;
  onResetScreen: () => void;
  onOpenDevMode: () => void;
}

function formatTimer(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = sec % 60;
  if (h > 0) return `${h}h ${String(m).padStart(2, "0")}m`;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatMatchDur(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${String(s).padStart(2, "0")}s` : `${s}s`;
}

function placeLabel(place: number, t: UIStrings): { text: string; cls: string } {
  if (place === 0) {
    return {
      text: t.placeInterrupted,
      cls: "border-white/15 bg-white/5 text-inkMuted",
    };
  }
  if (place === 1) {
    return {
      text: t.placeWin,
      cls: "border-gold/40 bg-gold/15 text-gold",
    };
  }
  if (place === 2) {
    return {
      text: t.placeTop2,
      cls: "border-accent/40 bg-accent/15 text-accent",
    };
  }
  if (place === 3) {
    return {
      text: "#3",
      cls: "border-statusWarn/35 bg-statusWarn/10 text-statusWarn",
    };
  }
  return {
    text: "#4",
    cls: "border-statusErr/35 bg-statusErr/10 text-statusErr",
  };
}

function friendlyPhase(phase: string): string {
  switch (phase) {
    case "deploy":
      return "Achats & placement";
    case "battle":
      return "Combat en cours";
    case "transition":
      return "Transition de manche...";
    case "paused":
      return "Session en pause";
    case "starting":
      return "Préparation de l'écran...";
    default:
      return "Recherche de partie...";
  }
}

function extractDeviceSerial(detail?: string): string | null {
  if (!detail) return null;
  const idx = detail.indexOf(":");
  if (idx === -1) return null;
  const raw = detail.slice(idx + 1).trim();
  const clean = raw.replace(/\s*\(.*?\)\s*/g, "").trim();
  return clean || null;
}

export function PlayerView({
  status,
  progress,
  config,
  prereqs,
  devices,
  dirtySession,
  history,
  busyAction,
  errorBanner,
  t,
  onMatchesChange,
  onRulerChange,
  onToggleOvernight,
  onUpdateBotRoot,
  onPickFolder,
  onSelectDevice,
  onRecoverDirty,
  onDismissDirty,
  onOpenOnboarding,
  onExportSupport,
  onStart,
  onStartCoach,
  onShareMatch,
  onPause,
  onResume,
  onStop,
  onRefreshPrereqs,
  onResetScreen,
  onOpenDevMode,
}: PlayerViewProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());
  const [exactInput, setExactInput] = useState(() =>
    config.default_matches === 0 ? "" : String(config.default_matches)
  );
  const [rootDraft, setRootDraft] = useState(config.bot_root);
  const [savingRoot, setSavingRoot] = useState(false);
  const [refreshingPrereqs, setRefreshingPrereqs] = useState(false);

  // Hold-to-repeat refs for fluid continuous stepper interaction
  const matchesRef = useRef(config.default_matches);
  matchesRef.current = config.default_matches;
  const holdDelayRef = useRef<number | null>(null);
  const holdIntervalRef = useRef<number | null>(null);

  const stopHold = useCallback(() => {
    if (holdDelayRef.current !== null) {
      window.clearTimeout(holdDelayRef.current);
      holdDelayRef.current = null;
    }
    if (holdIntervalRef.current !== null) {
      window.clearInterval(holdIntervalRef.current);
      holdIntervalRef.current = null;
    }
  }, []);

  useEffect(() => stopHold, [stopHold]);

  useEffect(() => {
    setExactInput(config.default_matches === 0 ? "" : String(config.default_matches));
  }, [config.default_matches]);

  useEffect(() => {
    setRootDraft(config.bot_root);
  }, [config.bot_root]);

  useEffect(() => {
    if (status.state !== "running") return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [status.state]);

  const adbItem = prereqs.find((p) => p.id === "adb");
  const scriptItem = prereqs.find((p) => p.id === "script");
  const pythonItem = prereqs.find((p) => p.id === "python");
  const fastItem = prereqs.find((p) => p.id === "scrcpy");

  const readyDevices = devices.filter((d) => d.state === "device");
  const unauthDevice = devices.find((d) => d.state === "unauthorized") ?? null;
  const activeDevice =
    readyDevices.find((d) => config.adb_serial && d.serial === config.adb_serial) ??
    readyDevices[0] ??
    null;

  const deviceReady = Boolean(adbItem?.ok);
  const deviceSerial = activeDevice?.serial ?? (deviceReady ? extractDeviceSerial(adbItem?.detail) : null);
  const scriptReady = scriptItem ? scriptItem.ok : true;
  const appReady = Boolean(scriptReady && (pythonItem?.ok ?? true));
  const allReady = deviceReady && appReady;

  const isRunning = status.state === "running";
  const isPaused = status.state === "paused";
  const isActive = isRunning || isPaused;
  const isBusy = busyAction !== null;

  const completedHistory = history.filter((m) => m.place >= 1 && m.place <= 4);
  const played = completedHistory.length;
  const top2Count = completedHistory.filter((m) => m.place <= 2).length;
  const top1Count = completedHistory.filter((m) => m.place === 1).length;
  const top2Pct = played > 0 ? Math.round((top2Count / played) * 100) : 0;

  let streak = 0;
  for (const m of completedHistory) {
    if (m.place <= 2) streak += 1;
    else break;
  }

  const headline = isRunning
    ? t.runningHeadline
    : isPaused
    ? t.pausedHeadline
    : status.state === "error"
    ? t.errorHeadline
    : !scriptReady
    ? t.setupFolderHeadline
    : allReady
    ? t.readyHeadline
    : t.connectDeviceHeadline;

  const elapsed =
    status.started_at_ms && isActive ? formatTimer(nowMs - status.started_at_ms) : null;

  const applyExactNumber = (raw: string) => {
    const digitsOnly = raw.replace(/[^0-9]/g, "");
    setExactInput(digitsOnly);
    if (digitsOnly === "") return;
    const parsed = Math.max(1, Math.min(999, parseInt(digitsOnly, 10)));
    onMatchesChange(parsed);
  };

  const stepMatches = useCallback(
    (delta: number) => {
      const cur = matchesRef.current;
      const base = cur === 0 ? 1 : cur;
      const next = Math.max(1, Math.min(999, base + delta));
      onMatchesChange(next);
    },
    [onMatchesChange]
  );

  const startHold = (delta: number) => {
    if (isActive) return;
    stepMatches(delta);
    stopHold();
    holdDelayRef.current = window.setTimeout(() => {
      holdIntervalRef.current = window.setInterval(() => stepMatches(delta), 85);
    }, 320);
  };

  const handleSaveRoot = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!rootDraft.trim()) return;
    setSavingRoot(true);
    try {
      await onUpdateBotRoot(rootDraft.trim());
    } finally {
      setSavingRoot(false);
    }
  };

  const handleBrowseRoot = async () => {
    const picked = await onPickFolder(rootDraft);
    if (picked) {
      setRootDraft(picked);
      setSavingRoot(true);
      try {
        await onUpdateBotRoot(picked);
      } finally {
        setSavingRoot(false);
      }
    }
  };

  // No artificial timer delay — spinner reflects real IPC execution (§1 Kill Latency)
  const handleManualRefresh = async () => {
    setRefreshingPrereqs(true);
    try {
      await onRefreshPrereqs();
    } finally {
      setRefreshingPrereqs(false);
    }
  };

  const launchCtaLabel =
    busyAction === "start"
      ? t.launchingBtn
      : config.overnight_mode
      ? t.launchNightBtn
      : config.default_matches === 0
      ? `${t.launchBtn} · ${t.nonStop}`
      : config.default_matches === 1
      ? `${t.launchBtn} · 1`
      : `${t.launchBtn} · ${config.default_matches}`;

  const matchSummaryLabel =
    config.default_matches === 0
      ? t.matchSummaryContinuous
      : config.default_matches === 1
      ? t.matchSummaryOne
      : `${config.default_matches} ${t.matchSummaryManySuffix}`;

  const matchPresets: Array<SegmentOption<number>> = [
    { label: "1", value: 1 },
    { label: "3", value: 3 },
    { label: "5", value: 5 },
    { label: "10", value: 10 },
    { label: t.nonStop, value: 0 },
  ];

  const liveMatchTotal = progress?.match_total || config.default_matches;
  const liveMatchCur = progress?.match_current || 0;
  const progressPct =
    liveMatchTotal > 0 ? Math.min(100, Math.round((liveMatchCur / liveMatchTotal) * 100)) : 0;

  const heroSurfaceCls = isRunning
    ? "border-statusOk/35 bg-[radial-gradient(48rem_16rem_at_10%_0%,rgba(48,209,88,0.09),transparent_65%)]"
    : isPaused
    ? "border-statusWarn/35 bg-[radial-gradient(48rem_16rem_at_10%_0%,rgba(255,159,10,0.09),transparent_65%)]"
    : status.state === "error"
    ? "border-statusErr/40 bg-[radial-gradient(48rem_16rem_at_10%_0%,rgba(255,69,58,0.09),transparent_65%)]"
    : allReady
    ? "border-accent/25 bg-[radial-gradient(48rem_16rem_at_10%_0%,rgba(50,173,230,0.075),transparent_65%)]"
    : "";

  const currentPhaseLabel = friendlyPhase(progress?.phase || "starting");

  return (
    <div className="mx-auto flex min-h-full max-w-5xl flex-col justify-between gap-3">
      <div className="space-y-3">
        {/* Crash Guard Banner (shown if previous session exited abnormally) */}
        <AnimatePresence initial={false}>
          {dirtySession && !isActive && (
            <motion.div
              key="dirty-session-guard"
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={SPRING_FLUID}
              className="overflow-hidden"
            >
              <Card className="p-3.5 border-statusWarn/45 bg-statusWarn/10">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <ShieldAlert className="h-4 w-4 shrink-0 text-statusWarn" />
                    <div className="text-xs">
                      <span className="font-semibold text-ink">
                        Session précédente interrompue brutalement
                      </span>
                      <span className="text-inkMuted ml-1.5">
                        — l'écran de ta tablette est peut-être resté en 900×1600 ou allumé en continu.
                      </span>
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <Button variant="ghost" size="sm" onClick={onDismissDirty}>
                      Ignorer
                    </Button>
                    <Button
                      variant="warn"
                      size="sm"
                      loading={busyAction === "reset"}
                      onClick={onRecoverDirty}
                    >
                      Restaurer l'écran
                    </Button>
                  </div>
                </div>
              </Card>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Guided First-Launch Setup Card (springs smoothly in/out when needed) */}
        <AnimatePresence initial={false}>
          {!scriptReady && (
            <motion.div
              key="setup-root-guide"
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: "auto" }}
              exit={{ opacity: 0, height: 0 }}
              transition={SPRING_FLUID}
              className="overflow-hidden"
            >
              <Card className="p-4 border-statusWarn/40 bg-statusWarn/5">
                <div className="flex items-start gap-3">
                  <FolderSearch className="mt-0.5 h-5 w-5 shrink-0 text-statusWarn" />
                  <div className="flex-1 space-y-2">
                    <div>
                      <h2 className="type-section text-ink">Dossier du bot introuvable</h2>
                      <p className="type-caption text-inkMuted mt-0.5">
                        Sélectionne le dossier contenant{" "}
                        <span className="font-mono text-ink">run_tablet.py</span> (enregistré durablement dans tes préférences Windows) :
                      </p>
                    </div>
                    <form onSubmit={handleSaveRoot} className="flex flex-wrap items-center gap-2">
                      <input
                        type="text"
                        value={rootDraft}
                        onChange={(e) => setRootDraft(e.target.value)}
                        placeholder="C:\Chemin\vers\merge-tactics-bot"
                        className="h-9 flex-1 min-w-[220px] rounded-inner border border-white/15 bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                      />
                      <Button
                        type="button"
                        variant="secondary"
                        size="md"
                        disabled={savingRoot}
                        onClick={handleBrowseRoot}
                      >
                        <FolderOpen className="h-4 w-4" />
                        Parcourir…
                      </Button>
                      <Button
                        type="submit"
                        variant="primary"
                        size="md"
                        loading={savingRoot}
                        disabled={!rootDraft.trim()}
                      >
                        Enregistrer
                      </Button>
                    </form>
                  </div>
                </div>
              </Card>
            </motion.div>
          )}
        </AnimatePresence>

        {/* Hero Launch Surface */}
        <Card className={`p-4 transition-colors duration-300 ${heroSurfaceCls}`}>
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div className="max-w-xl space-y-1">
              <div className="flex flex-wrap items-center gap-2.5">
                <StatusBadge
                  state={status.state}
                  stoppedLabel={allReady ? t.statusReady : t.statusWaiting}
                  labels={{
                    running: t.statusRunning,
                    paused: t.statusPaused,
                    stopped: t.statusReady,
                    error: t.statusError,
                  }}
                />
                {elapsed && (
                  <span
                    className={`font-mono text-xs tabular-nums ${
                      isPaused ? "text-statusWarn" : "text-inkMuted"
                    }`}
                  >
                    {t.matchCountLabel} · {elapsed}
                  </span>
                )}
                {!isActive && !deviceReady && scriptReady && (
                  <span className="inline-flex items-center gap-1 rounded-full border border-statusErr/35 bg-statusErr/10 px-2 py-0.5 text-[11px] font-medium text-statusErr">
                    <AlertCircle className="h-3 w-3" />
                    {t.usbRequiredBadge}
                  </span>
                )}
              </div>
              <h1 className="type-title text-ink">{headline}</h1>
              <p className="text-xs text-inkMuted leading-relaxed">
                {isPaused ? t.heroSubPaused : isRunning ? t.heroSubRunning : t.heroSubReady}
              </p>
            </div>

            {/* Cohesive Command Cluster */}
            <div className="flex flex-wrap items-center gap-2">
              {!isActive ? (
                <>
                  <Button
                    variant="primary"
                    size="lg"
                    loading={busyAction === "start"}
                    disabled={isBusy || !scriptReady}
                    onClick={onStart}
                    className="h-10 px-5"
                  >
                    {busyAction !== "start" && <Play className="h-4 w-4 fill-current" />}
                    {launchCtaLabel}
                  </Button>

                  <Button
                    variant="secondary"
                    size="lg"
                    disabled
                    className="h-10 px-3.5"
                  >
                    <Pause className="h-4 w-4" />
                    {t.pauseBtn}
                  </Button>
                </>
              ) : isPaused ? (
                <Button
                  variant="primary"
                  size="lg"
                  loading={busyAction === "resume"}
                  disabled={isBusy}
                  onClick={onResume}
                  className="h-10 min-w-[132px] px-5"
                >
                  {busyAction !== "resume" && <Play className="h-4 w-4 fill-current" />}
                  {busyAction === "resume" ? t.resumingBtn : t.resumeBtn}
                </Button>
              ) : (
                <Button
                  variant="warn"
                  size="lg"
                  loading={busyAction === "pause"}
                  disabled={isBusy}
                  onClick={onPause}
                  className="h-10 min-w-[112px] px-5"
                >
                  {busyAction !== "pause" && <Pause className="h-4 w-4" />}
                  {t.pauseBtn}
                </Button>
              )}

              <Button
                variant="danger"
                size="lg"
                loading={busyAction === "stop"}
                disabled={!isActive || isBusy}
                onClick={onStop}
                className="h-10 px-4"
              >
                {busyAction !== "stop" && <Square className="h-3.5 w-3.5 fill-current" />}
                {busyAction === "stop" ? t.stoppingBtn : t.stopBtn}
              </Button>
            </div>
          </div>

          {/* Fluid Spring Live Progress Strip (zero abrupt DOM jump) */}
          <AnimatePresence initial={false}>
            {isActive && (
              <motion.div
                key="player-live-progress"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={SPRING_FLUID}
                className="overflow-hidden"
              >
                <div
                  className={`mt-3 rounded-inner border px-3.5 py-2 space-y-1.5 transition-colors ${
                    isPaused
                      ? "border-statusWarn/30 bg-canvas/85"
                      : "border-white/10 bg-canvas/85"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`font-semibold ${
                          isPaused ? "text-statusWarn" : "text-accent"
                        }`}
                      >
                        {isPaused ? `En pause — ${currentPhaseLabel}` : currentPhaseLabel}
                      </span>
                      {progress && progress.round > 0 && (
                        <span className="rounded-md border border-white/10 bg-surface px-2 py-0.5 font-mono text-[11px] text-ink tabular-nums">
                          Round {progress.round}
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
                        ? `Partie ${Math.max(1, liveMatchCur)} / ${liveMatchTotal}`
                        : liveMatchCur > 0
                        ? `Partie ${liveMatchCur} · Non-stop`
                        : "Session Non-stop"}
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

          {/* Session Controls: Ruler + Mode Nuit + Exact Match Stepper & Presets */}
          <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2.5 border-t border-white/[0.06] pt-3">
            {/* Left: Ruler Selector + Night Mode Toggle */}
            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex items-center gap-1.5 rounded-inner border border-white/10 bg-canvas/85 pl-2.5 pr-1.5 h-8">
                <Crown className="h-3.5 w-3.5 text-gold shrink-0" />
                <select
                  aria-label={t.rulerLabel}
                  disabled={isActive}
                  value={config.ruler}
                  onChange={(e) => onRulerChange(e.target.value as RulerId)}
                  className="bg-transparent text-xs font-medium text-ink focus:outline-none disabled:opacity-50"
                >
                  {RULER_CATALOG.map((r) => (
                    <option key={r.id} value={r.id} className="bg-surface text-ink">
                      {r.name} ({r.badge})
                    </option>
                  ))}
                </select>
              </div>

              <button
                type="button"
                disabled={isActive}
                onClick={() => onToggleOvernight(!config.overnight_mode)}
                title={`Mode Nuit sécurisé : arrêt auto batterie ≤ ${config.min_battery}%, temp ≥ ${config.max_temp_c}°C, max ${config.max_hours}h`}
                className={`press-tactile inline-flex h-8 items-center gap-1.5 rounded-inner border px-2.5 text-xs font-medium disabled:opacity-50 ${
                  config.overnight_mode
                    ? "border-accent/50 bg-accent/15 text-accent"
                    : "border-white/10 bg-canvas/85 text-inkMuted hover:text-ink"
                }`}
              >
                <Moon className="h-3.5 w-3.5" />
                {t.nightModeLabel}
              </button>

              <button
                type="button"
                disabled={isActive || isBusy || !scriptReady}
                onClick={onStartCoach}
                title="AI Live Coach 0-clic : lit ton écran en résolution native et conseille achats & placements sans aucun tap"
                className="press-tactile inline-flex h-8 items-center gap-1.5 rounded-inner border border-accent/30 bg-accent/10 px-2.5 text-xs font-medium text-accent hover:bg-accent/15 disabled:opacity-45"
              >
                <Eye className="h-3.5 w-3.5" />
                {t.coachBtn}
              </button>
            </div>

            {/* Right: Either Night Mode Guard Summary OR Exact Match Stepper + Presets */}
            {config.overnight_mode ? (
              <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono text-inkMuted">
                <span className="rounded-md border border-accent/30 bg-accent/10 px-2 py-1 text-accent">
                  Bat ≥ {config.min_battery}% · ≤ {config.max_temp_c}°C · Max {config.max_hours}h · Auto-reprise
                </span>
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-2">
                <span className="hidden lg:inline type-caption text-inkMuted">{matchSummaryLabel}</span>
                {/* Continuous hold-to-repeat numeric stepper */}
                <div className="flex items-center rounded-inner border border-white/10 bg-canvas/85">
                  <button
                    type="button"
                    disabled={isActive || config.default_matches === 1}
                    onPointerDown={() => startHold(-1)}
                    onPointerUp={stopHold}
                    onPointerLeave={stopHold}
                    onPointerCancel={stopHold}
                    aria-label="Diminuer le nombre de parties"
                    className="press-tactile flex h-8 w-8 items-center justify-center rounded-l-inner text-inkMuted hover:text-ink hover:bg-white/5 disabled:opacity-35"
                  >
                    <Minus className="h-3.5 w-3.5" />
                  </button>
                  <input
                    type="text"
                    inputMode="numeric"
                    aria-label="Nombre exact de parties"
                    disabled={isActive}
                    value={exactInput}
                    maxLength={3}
                    placeholder="∞"
                    onChange={(e) => applyExactNumber(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "ArrowUp") {
                        e.preventDefault();
                        stepMatches(1);
                      } else if (e.key === "ArrowDown") {
                        e.preventDefault();
                        stepMatches(-1);
                      }
                    }}
                    onBlur={() => {
                      if (exactInput === "" && config.default_matches !== 0) {
                        setExactInput(String(config.default_matches));
                      }
                    }}
                    className="h-8 w-11 bg-transparent text-center font-mono text-xs font-semibold text-ink focus:outline-none disabled:opacity-50 tabular-nums"
                  />
                  <button
                    type="button"
                    disabled={isActive || config.default_matches >= 999}
                    onPointerDown={() => startHold(1)}
                    onPointerUp={stopHold}
                    onPointerLeave={stopHold}
                    onPointerCancel={stopHold}
                    aria-label="Augmenter le nombre de parties"
                    className="press-tactile flex h-8 w-8 items-center justify-center rounded-r-inner text-inkMuted hover:text-ink hover:bg-white/5 disabled:opacity-35"
                  >
                    <Plus className="h-3.5 w-3.5" />
                  </button>
                </div>

                <SegmentedControl
                  options={matchPresets}
                  value={config.default_matches}
                  onChange={onMatchesChange}
                  layoutId="player-match-presets"
                  disabled={isActive}
                  tone="accent"
                />
              </div>
            )}
          </div>

          <AnimatePresence initial={false}>
            {errorBanner && (
              <motion.div
                key="player-error"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={SPRING_FLUID}
                className="overflow-hidden"
              >
                <div className="mt-3 flex items-center gap-2 rounded-inner border border-statusErr/40 bg-statusErr/15 px-3 py-2 text-xs text-statusErr">
                  <AlertCircle className="h-4 w-4 shrink-0" />
                  <span>
                    Impossible de lancer le bot ({errorBanner}). Vérifie le câble USB et le débogage Android.
                  </span>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </Card>

        {/* Unified Pre-Flight Readiness Surface (InsetGroup — zero nested box clutter) */}
        <InsetGroup>
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2">
            <span className="type-overline text-inkMuted">{t.prepHeader}</span>
            <div className="flex items-center gap-1">
              <Button
                variant="ghost"
                size="sm"
                onClick={onOpenOnboarding}
                title="Gérer les appareils USB / BlueStacks / Wi-Fi ADB et tester l'écran"
              >
                <Wifi className="h-3.5 w-3.5 text-accent" />
                {t.devicesGuideBtn}
              </Button>
              <Button
                variant="ghost"
                size="sm"
                loading={busyAction === "reset"}
                disabled={isActive || !deviceReady || isBusy}
                onClick={onResetScreen}
                title="Restaure la résolution d'origine de ta tablette en 1 clic si l'écran est resté réduit"
              >
                {busyAction !== "reset" && <MonitorCheck className="h-3.5 w-3.5" />}
                {t.restoreScreenBtn}
              </Button>
              <Button
                variant="ghost"
                size="sm"
                disabled={isActive || refreshingPrereqs}
                onClick={handleManualRefresh}
                title="Actualise la détection USB de ta tablette"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${refreshingPrereqs ? "animate-spin text-accent" : ""}`}
                />
                {t.recheckBtn}
              </Button>
            </div>
          </div>

          <div className="grid grid-cols-1 divide-y md:grid-cols-3 md:divide-y-0 md:divide-x divide-white/[0.06]">
            {/* 1. USB / Emulator Device */}
            <div
              className={`px-4 py-2.5 space-y-1 transition-colors ${
                deviceReady ? "" : unauthDevice ? "bg-statusWarn/10" : "bg-statusErr/10"
              }`}
            >
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-xs font-semibold text-ink">
                  <Smartphone className="h-3.5 w-3.5 text-accent shrink-0" />
                  {t.prepDeviceTitle}
                </span>
                {deviceReady ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-statusOk/30 bg-statusOk/15 px-2 py-0.5 font-mono text-[10px] text-statusOk">
                    <CheckCircle2 className="h-3 w-3" />
                    {deviceSerial ? deviceSerial.slice(0, 14) : t.statusReady}
                  </span>
                ) : unauthDevice ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-statusWarn/35 bg-statusWarn/15 px-2 py-0.5 text-[10px] font-medium text-statusWarn">
                    <AlertCircle className="h-3 w-3" />
                    {t.prepDeviceUnauthBadge}
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full border border-statusErr/35 bg-statusErr/15 px-2 py-0.5 text-[10px] font-medium text-statusErr">
                    <AlertCircle className="h-3 w-3" />
                    {t.prepDeviceAbsentBadge}
                  </span>
                )}
              </div>

              {deviceReady && readyDevices.length > 1 ? (
                <div className="flex items-center gap-1.5 pt-0.5">
                  <select
                    aria-label={t.prepDeviceTitle}
                    disabled={isActive}
                    value={config.adb_serial ?? ""}
                    onChange={(e) => onSelectDevice(e.target.value || null)}
                    className="h-6 flex-1 min-w-0 rounded-md border border-white/15 bg-canvas px-1.5 text-[11px] text-ink focus:border-accent focus:outline-none disabled:opacity-50"
                  >
                    <option value="">Auto ({readyDevices[0].model})</option>
                    {readyDevices.map((d) => (
                      <option key={d.serial} value={d.serial}>
                        {d.model} ({d.serial})
                      </option>
                    ))}
                  </select>
                </div>
              ) : (
                <p className="type-caption text-inkMuted flex flex-wrap items-center gap-x-2">
                  {deviceReady && activeDevice ? (
                    <>
                      <span className="text-ink font-medium">{activeDevice.model}</span>
                      {activeDevice.battery_pct !== null && (
                        <span className="inline-flex items-center gap-0.5 font-mono text-[10px] tabular-nums">
                          <Battery className="h-3 w-3 text-statusOk" />
                          {activeDevice.battery_pct}%
                        </span>
                      )}
                      {activeDevice.temp_c !== null && (
                        <span className="font-mono text-[10px] tabular-nums">
                          {Math.round(activeDevice.temp_c)}°C
                        </span>
                      )}
                    </>
                  ) : deviceReady ? (
                    t.prepDeviceReadyFallback
                  ) : unauthDevice ? (
                    t.prepDeviceUnauthHint
                  ) : (
                    t.prepDeviceAbsentHint
                  )}
                </p>
              )}
            </div>

            {/* 2. Spanish Game */}
            <div className="px-4 py-2.5 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-xs font-semibold text-ink">
                  <Gamepad2 className="h-3.5 w-3.5 text-accent shrink-0" />
                  {t.prepGameTitle}
                </span>
                <span className="inline-flex items-center gap-1 rounded-full border border-accent/30 bg-accent/10 px-2 py-0.5 text-[10px] font-medium text-accent">
                  <Info className="h-3 w-3" />
                  {t.prepGameBadge}
                </span>
              </div>
              <p className="type-caption text-inkMuted">
                {t.prepGameHintPre} <strong className="text-ink">{t.prepGameHintLang}</strong>
                {t.prepGameHintPost}
                <strong className="text-ink">Batalla</strong>).
              </p>
            </div>

            {/* 3. Responsiveness */}
            <div className="px-4 py-2.5 space-y-1">
              <div className="flex items-center justify-between gap-2">
                <span className="flex items-center gap-2 text-xs font-semibold text-ink">
                  <Sparkles className="h-3.5 w-3.5 text-accent shrink-0" />
                  {t.prepSpeedTitle}
                </span>
                {fastItem?.ok ? (
                  <span className="inline-flex items-center gap-1 rounded-full border border-statusOk/30 bg-statusOk/15 px-2 py-0.5 text-[10px] font-medium text-statusOk">
                    <CheckCircle2 className="h-3 w-3" />
                    {t.prepSpeedFastBadge}
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1 rounded-full border border-statusWarn/35 bg-statusWarn/15 px-2 py-0.5 text-[10px] font-medium text-statusWarn">
                    <AlertCircle className="h-3 w-3" />
                    {t.prepSpeedStdBadge}
                  </span>
                )}
              </div>
              <p className="type-caption text-inkMuted">
                {fastItem?.ok ? t.prepSpeedFastDesc : t.prepSpeedStdDesc}
              </p>
            </div>
          </div>
        </InsetGroup>

        {/* Unified KPIs Group + Last 5 Matches */}
        <div className="grid grid-cols-1 gap-3 md:grid-cols-12">
          {/* Single Grouped KPI Surface (replaces 3 separate stacked boxes) */}
          <InsetGroup className="md:col-span-5 flex flex-col justify-between">
            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div>
                <div className="type-caption text-inkMuted">{t.playedLabel}</div>
                <div className="mt-0.5 flex items-baseline gap-2">
                  <span className="type-kpi text-ink">{played}</span>
                  <span className="type-caption text-inkMuted">{t.playedUnit}</span>
                </div>
              </div>
              <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-inner border border-white/[0.08] bg-white/[0.04] text-inkMuted">
                <Trophy className="h-4 w-4" />
              </div>
            </div>

            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div className="flex-1 min-w-0">
                <div className="type-caption text-inkMuted">{t.top2Label}</div>
                <div className="mt-0.5 flex items-baseline gap-2">
                  <span
                    className={`type-kpi ${
                      top2Pct >= 60 ? "text-statusOk" : "text-accent"
                    }`}
                  >
                    {top2Pct}%
                  </span>
                  <span className="type-caption text-inkMuted truncate">
                    {top1Count} Top 1 · {top2Count} Top 2
                  </span>
                </div>
                <div className="mt-1.5 h-1 w-full max-w-[160px] overflow-hidden rounded-full bg-white/10">
                  <motion.div
                    initial={false}
                    animate={{ width: `${top2Pct}%` }}
                    transition={SPRING_FLUID}
                    className={`h-full rounded-full ${
                      top2Pct >= 60 ? "bg-statusOk" : "bg-accent"
                    }`}
                  />
                </div>
              </div>
              <div
                className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-inner border border-white/[0.08] bg-white/[0.04] ${
                  top2Pct >= 60 ? "text-statusOk" : "text-accent"
                }`}
              >
                <Award className="h-4 w-4" />
              </div>
            </div>

            <div className="flex items-center justify-between gap-3 px-4 py-3">
              <div>
                <div className="type-caption text-inkMuted">{t.streakLabel}</div>
                <div className="mt-0.5 flex items-baseline gap-2">
                  <span
                    className={`type-kpi ${streak > 0 ? "text-statusOk" : "text-ink"}`}
                  >
                    {streak}
                  </span>
                  <span className="type-caption text-inkMuted">
                    {streak > 1 ? t.streakPlural : streak === 1 ? t.streakOne : t.streakIdle}
                  </span>
                </div>
              </div>
              <div
                className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-inner border border-white/[0.08] bg-white/[0.04] ${
                  streak > 0 ? "text-statusOk" : "text-inkMuted"
                }`}
              >
                <Flame className="h-4 w-4" />
              </div>
            </div>
          </InsetGroup>

          {/* Last 5 Matches */}
          <Card className="p-4 md:col-span-7 flex flex-col">
            <div className="mb-2 flex items-center justify-between">
              <h2 className="type-section text-ink">{t.recentMatchesTitle}</h2>
              <span className="type-caption text-inkMuted">{t.recentMatchesSub}</span>
            </div>

            {history.length === 0 ? (
              <div className="flex flex-1 items-center justify-center rounded-inner border border-dashed border-white/10 py-8 text-xs text-inkMuted">
                {t.noMatchesYet}
              </div>
            ) : (
              <div className="divide-y divide-white/[0.06] flex-1 flex flex-col justify-center">
                {history.slice(0, 5).map((m) => {
                  const badge = placeLabel(m.place, t);
                  return (
                    <div
                      key={m.id}
                      className="flex items-center justify-between gap-3 py-1.5 text-xs hover:bg-white/[0.03] -mx-2 px-2 rounded-lg transition-colors"
                    >
                      <div className="flex items-center gap-3 min-w-0">
                        <span
                          className={`inline-flex w-[88px] shrink-0 items-center justify-center rounded-md border px-2 py-0.5 font-semibold text-[11px] ${badge.cls}`}
                        >
                          {badge.text}
                        </span>
                        {typeof m.trophies === "number" && (
                          <span
                            className={`inline-flex w-10 shrink-0 items-center justify-center rounded-md border px-1 py-0.5 font-mono text-[10px] font-semibold tabular-nums ${
                              m.trophies >= 0
                                ? "border-statusOk/30 bg-statusOk/10 text-statusOk"
                                : "border-statusErr/30 bg-statusErr/10 text-statusErr"
                            }`}
                          >
                            {m.trophies >= 0 ? `+${m.trophies}` : m.trophies}
                          </span>
                        )}
                        <span className="w-7 shrink-0 font-mono font-medium text-ink tabular-nums">
                          {m.round}
                        </span>
                        <span className="w-16 shrink-0 font-mono text-inkMuted tabular-nums">
                          {formatMatchDur(m.duration_s)}
                        </span>
                        {m.stars_3 > 0 ? (
                          <span
                            title={`${m.stars_3} unité(s) 3★ · ${m.stars_2plus} unité(s) 2★+`}
                            className="hidden sm:inline-flex items-center gap-1 rounded-md border border-gold/35 bg-gold/10 px-1.5 py-0.5 font-mono text-[10px] text-gold tabular-nums"
                          >
                            <Star className="h-2.5 w-2.5 fill-gold text-gold" />
                            {m.stars_3}× 3★
                          </span>
                        ) : m.stars_2plus > 0 ? (
                          <span
                            title={`${m.stars_2plus} unité(s) 2★+`}
                            className="hidden sm:inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/[0.03] px-1.5 py-0.5 font-mono text-[10px] text-inkMuted tabular-nums"
                          >
                            {m.stars_2plus}× 2★
                          </span>
                        ) : null}
                      </div>
                      <div className="flex items-center gap-2 shrink-0">
                        <span className="font-mono text-[11px] text-inkMuted tabular-nums">
                          {m.timestamp}
                        </span>
                        <button
                          type="button"
                          onClick={() => onShareMatch(m)}
                          title="Générer une Carte Victoire PNG HD"
                          className="press-tactile rounded-md p-1 text-inkMuted hover:bg-white/10 hover:text-gold"
                        >
                          <Share2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </Card>
        </div>
      </div>

      {/* Calm Footer with 1-Click Anonymized Support Bundle + Dev Mode */}
      <footer className="flex flex-wrap items-center justify-between gap-2 px-1 pt-0.5 type-caption text-inkMuted">
        <div className="flex flex-wrap items-center gap-3">
          <span>{t.footerLocal}</span>
          <button
            type="button"
            disabled={busyAction === "support"}
            onClick={onExportSupport}
            className="press-tactile inline-flex items-center gap-1 text-inkMuted hover:text-accent disabled:opacity-50"
          >
            <LifeBuoy className="h-3 w-3 shrink-0" />
            <span>{busyAction === "support" ? "Export..." : t.supportBtn}</span>
          </button>
        </div>
        <button
          type="button"
          onClick={onOpenDevMode}
          className="press-tactile inline-flex items-center gap-1.5 text-inkMuted hover:text-accent"
        >
          <Lock className="h-3 w-3 shrink-0" />
          <span>{t.devModeFooter}</span>
          <Kbd>Ctrl+Shift+D</Kbd>
        </button>
      </footer>
    </div>
  );
}
