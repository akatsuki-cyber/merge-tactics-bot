import { useEffect, useState } from "react";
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
  Lock,
  Minus,
  Plus,
  MonitorCheck,
  FolderSearch,
  Heart,
} from "lucide-react";
import type {
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  MatchRecord,
  PrereqItem,
} from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";
import { StatusBadge } from "../components/StatusBadge";

interface PlayerViewProps {
  status: BotStatusPayload;
  progress: BotProgressPayload | null;
  config: BotConfig;
  prereqs: PrereqItem[];
  history: MatchRecord[];
  busy: boolean;
  errorBanner: string | null;
  onMatchesChange: (n: number) => void;
  onUpdateBotRoot: (path: string) => Promise<void>;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onRefreshPrereqs: () => void;
  onResetScreen: () => void;
  onOpenDevMode: () => void;
}

const MATCH_PRESETS: Array<{ label: string; value: number }> = [
  { label: "1", value: 1 },
  { label: "3", value: 3 },
  { label: "5", value: 5 },
  { label: "10", value: 10 },
  { label: "Non-stop", value: 0 },
];

function formatTimer(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatMatchDur(sec: number): string {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m > 0 ? `${m}m ${String(s).padStart(2, "0")}s` : `${s}s`;
}

function placeLabel(place: number): { text: string; cls: string } {
  if (place === 1) return { text: "#1 Victoire", cls: "border-statusOk/40 bg-statusOk/15 text-statusOk" };
  if (place === 2) return { text: "#2 Top 2", cls: "border-accent/40 bg-accent/15 text-accent" };
  if (place === 3) return { text: "#3", cls: "border-statusWarn/40 bg-statusWarn/15 text-statusWarn" };
  return { text: "#4", cls: "border-statusErr/40 bg-statusErr/15 text-statusErr" };
}

function friendlyPhase(phase: string): string {
  switch (phase) {
    case "deploy":
      return "Phase d'achats & placement";
    case "battle":
      return "Combat en cours";
    case "paused":
      return "En pause";
    case "starting":
      return "Préparation de l'écran...";
    default:
      return "Recherche de partie...";
  }
}

export function PlayerView({
  status,
  progress,
  config,
  prereqs,
  history,
  busy,
  errorBanner,
  onMatchesChange,
  onUpdateBotRoot,
  onStart,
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

  useEffect(() => {
    setExactInput(config.default_matches === 0 ? "" : String(config.default_matches));
  }, [config.default_matches]);

  useEffect(() => {
    setRootDraft(config.bot_root);
  }, [config.bot_root]);

  useEffect(() => {
    if (status.state !== "running" && status.state !== "paused") return;
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [status.state]);

  const adbItem = prereqs.find((p) => p.id === "adb");
  const scriptItem = prereqs.find((p) => p.id === "script");
  const pythonItem = prereqs.find((p) => p.id === "python");
  const fastItem = prereqs.find((p) => p.id === "scrcpy");

  const deviceReady = Boolean(adbItem?.ok);
  const scriptReady = scriptItem ? scriptItem.ok : true;
  const appReady = Boolean(scriptReady && (pythonItem?.ok ?? true));
  const allReady = deviceReady && appReady;

  const isRunning = status.state === "running";
  const isPaused = status.state === "paused";
  const isActive = isRunning || isPaused;

  const played = history.length;
  const top2Count = history.filter((m) => m.place <= 2).length;
  const top1Count = history.filter((m) => m.place === 1).length;
  const top2Pct = played > 0 ? Math.round((top2Count / played) * 100) : 0;

  let streak = 0;
  for (const m of history) {
    if (m.place <= 2) streak += 1;
    else break;
  }

  const headline =
    status.state === "running"
      ? "Le bot joue en ce moment"
      : status.state === "paused"
      ? "Session en pause"
      : status.state === "error"
      ? "Un problème est survenu"
      : !scriptReady
      ? "Indique le dossier du bot"
      : allReady
      ? "Tout est prêt pour jouer"
      : "Branche ta tablette ou ton téléphone";

  const elapsed =
    status.started_at_ms && isActive ? formatTimer(nowMs - status.started_at_ms) : null;

  const applyExactNumber = (raw: string) => {
    const digitsOnly = raw.replace(/[^0-9]/g, "");
    setExactInput(digitsOnly);
    if (digitsOnly === "") return;
    const parsed = Math.max(1, Math.min(999, parseInt(digitsOnly, 10)));
    onMatchesChange(parsed);
  };

  const stepMatches = (delta: number) => {
    const base = config.default_matches === 0 ? 1 : config.default_matches;
    const next = Math.max(1, Math.min(999, base + delta));
    onMatchesChange(next);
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

  const matchSummaryLabel =
    config.default_matches === 0
      ? "En continu (jusqu'à arrêt manuel)"
      : config.default_matches === 1
      ? "1 partie exacte"
      : `${config.default_matches} parties exactes`;

  const liveMatchTotal = progress?.match_total || config.default_matches;
  const liveMatchCur = progress?.match_current || 0;
  const progressPct =
    liveMatchTotal > 0 ? Math.min(100, Math.round((liveMatchCur / liveMatchTotal) * 100)) : 0;

  return (
    <div className="mx-auto max-w-4xl space-y-5 py-2">
      {/* Guided First-Launch Setup Card (only shown if bot folder isn't auto-detected) */}
      {!scriptReady && (
        <Card className="p-4 border-statusWarn/45 bg-statusWarn/5">
          <div className="flex items-start gap-3">
            <FolderSearch className="mt-0.5 h-5 w-5 shrink-0 text-statusWarn" />
            <div className="flex-1 space-y-2">
              <div>
                <h2 className="text-sm font-semibold text-ink">Dossier du bot introuvable</h2>
                <p className="text-xs text-inkMuted">
                  Place l'application dans le dossier du bot, ou indique ci-dessous le chemin du dossier contenant le bot :
                </p>
              </div>
              <form onSubmit={handleSaveRoot} className="flex flex-wrap items-center gap-2">
                <input
                  type="text"
                  value={rootDraft}
                  onChange={(e) => setRootDraft(e.target.value)}
                  placeholder="C:\Chemin\vers\merge-tactics-bot"
                  className="h-9 flex-1 min-w-[240px] rounded-md border border-borderSubtle bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                />
                <Button type="submit" variant="primary" size="md" disabled={savingRoot || !rootDraft.trim()}>
                  Enregistrer & vérifier
                </Button>
              </form>
            </div>
          </div>
        </Card>
      )}

      {/* Hero Launch Card */}
      <Card className="p-6">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="max-w-lg space-y-1.5">
            <div className="flex items-center gap-2.5">
              <StatusBadge state={status.state} />
              {elapsed && (
                <span className="font-mono text-xs text-inkMuted tabular-nums">
                  En cours depuis {elapsed}
                </span>
              )}
            </div>
            <h1 className="text-xl font-semibold text-ink tracking-tight">{headline}</h1>
            <p className="text-sm text-inkMuted">
              {isPaused
                ? "Le bot suspend ses actions. Clique sur Reprendre pour continuer ou sur Arrêter pour fermer proprement."
                : isRunning
                ? "Tu peux laisser l'appareil posé : le bot gère les achats, les fusions et le placement automatiquement."
                : "Choisis exactement le nombre de parties à jouer puis clique sur Lancer. La résolution de ton écran est restaurée automatiquement à la fin."}
            </p>
          </div>

          {/* Always-visible Launch / Pause-Resume / Stop controls */}
          <div className="flex flex-wrap items-center gap-2">
            {!isActive ? (
              <Button
                variant="primary"
                size="lg"
                disabled={busy || !scriptReady}
                onClick={onStart}
                className="h-11 px-5 text-sm font-semibold"
              >
                <Play className="h-4 w-4 fill-current" />
                Lancer
              </Button>
            ) : isPaused ? (
              <Button
                variant="primary"
                size="lg"
                disabled={busy}
                onClick={onResume}
                className="h-11 px-5 text-sm font-semibold"
              >
                <Play className="h-4 w-4 fill-current" />
                Reprendre
              </Button>
            ) : (
              <Button
                variant="warn"
                size="lg"
                disabled={busy}
                onClick={onPause}
                className="h-11 px-5 text-sm font-semibold"
              >
                <Pause className="h-4 w-4" />
                Pause
              </Button>
            )}

            {!isActive && (
              <Button
                variant="ghost"
                size="lg"
                disabled
                title="Disponible une fois le bot lancé"
                className="h-11 px-4"
              >
                <Pause className="h-4 w-4" />
                Pause
              </Button>
            )}

            <Button
              variant="danger"
              size="lg"
              disabled={!isActive || busy}
              onClick={onStop}
              className="h-11 px-4"
            >
              <Square className="h-3.5 w-3.5 fill-current" />
              Arrêter
            </Button>
          </div>
        </div>

        {/* Live Match Progress Strip (when running or paused) */}
        {isActive && (
          <div className="mt-4 rounded-md border border-borderSubtle bg-canvas px-4 py-3 space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
              <div className="flex flex-wrap items-center gap-2.5">
                <span className="font-semibold text-accent">
                  {friendlyPhase(isPaused ? "paused" : progress?.phase || "starting")}
                </span>
                {progress && progress.round > 0 && (
                  <span className="rounded border border-borderSubtle bg-surface px-2 py-0.5 font-mono text-[11px] text-ink">
                    Round {progress.round}
                  </span>
                )}
                {progress?.hp !== null && progress?.hp !== undefined && (
                  <span className="inline-flex items-center gap-1 rounded border border-borderSubtle bg-surface px-2 py-0.5 font-mono text-[11px] text-ink">
                    <Heart className="h-3 w-3 text-statusErr" />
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
              <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface">
                <div
                  className="h-full rounded-full bg-accent transition-all duration-500"
                  style={{ width: `${Math.max(6, progressPct)}%` }}
                />
              </div>
            )}
          </div>
        )}

        {/* Exact Match Count Selector + Quick Presets */}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-borderSubtle pt-4">
          <div>
            <div className="text-xs font-medium text-ink">Nombre de parties à enchaîner</div>
            <div className="text-[11px] text-inkMuted">{matchSummaryLabel}</div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {/* Exact numeric stepper */}
            <div className="flex items-center rounded-md border border-borderSubtle bg-canvas">
              <button
                type="button"
                disabled={isActive || config.default_matches === 1}
                onClick={() => stepMatches(-1)}
                aria-label="Diminuer le nombre de parties"
                className="flex h-8 w-8 items-center justify-center text-inkMuted hover:text-ink hover:bg-surfaceHover disabled:opacity-40 rounded-l-md"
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
                onBlur={() => {
                  if (exactInput === "" && config.default_matches !== 0) {
                    setExactInput(String(config.default_matches));
                  }
                }}
                className="h-8 w-14 bg-transparent text-center font-mono text-xs font-semibold text-ink focus:outline-none disabled:opacity-50 tabular-nums"
              />
              <button
                type="button"
                disabled={isActive || config.default_matches >= 999}
                onClick={() => stepMatches(1)}
                aria-label="Augmenter le nombre de parties"
                className="flex h-8 w-8 items-center justify-center text-inkMuted hover:text-ink hover:bg-surfaceHover disabled:opacity-40 rounded-r-md"
              >
                <Plus className="h-3.5 w-3.5" />
              </button>
            </div>

            {/* Quick presets */}
            <div className="flex flex-wrap items-center gap-1.5">
              {MATCH_PRESETS.map((preset) => {
                const selected = config.default_matches === preset.value;
                return (
                  <button
                    key={preset.value}
                    type="button"
                    disabled={isActive}
                    onClick={() => onMatchesChange(preset.value)}
                    className={`rounded-md border px-2.5 py-1.5 text-xs font-medium transition-colors disabled:opacity-50 ${
                      selected
                        ? "border-accent bg-accent/15 text-accent"
                        : "border-borderSubtle bg-canvas text-inkMuted hover:text-ink hover:bg-surfaceHover"
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {errorBanner && (
          <div className="mt-4 flex items-center gap-2 rounded-md border border-statusErr/40 bg-statusErr/10 px-3 py-2.5 text-xs text-statusErr">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>
              Impossible de lancer le bot pour l'instant ({errorBanner}). Vérifie que ta tablette est bien branchée en USB.
            </span>
          </div>
        )}
      </Card>

      {/* 3-Step Friendly Setup Checklist */}
      <Card className="p-5">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-sm font-semibold text-ink">Avant de commencer (3 vérifications simples)</h2>
          <div className="flex items-center gap-1.5">
            <Button
              variant="ghost"
              size="sm"
              disabled={isActive || !deviceReady}
              onClick={onResetScreen}
              title="Restaure la résolution d'origine de ta tablette en 1 clic si l'écran est resté réduit"
            >
              <MonitorCheck className="h-3.5 w-3.5" />
              Restaurer l'écran
            </Button>
            <Button variant="ghost" size="sm" onClick={onRefreshPrereqs}>
              <RefreshCw className="h-3.5 w-3.5" />
              Re-vérifier
            </Button>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          <div className="rounded-md border border-borderSubtle bg-canvas p-3.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-xs font-semibold text-ink">
                <Smartphone className="h-4 w-4 text-accent" />
                1. Appareil en USB
              </span>
              {deviceReady ? (
                <CheckCircle2 className="h-4 w-4 text-statusOk" />
              ) : (
                <AlertCircle className="h-4 w-4 text-statusErr" />
              )}
            </div>
            <p className="text-xs text-inkMuted">
              {deviceReady
                ? "Ta tablette / ton téléphone est connecté et prêt (détection auto)."
                : "Branche le câble USB et active le « Débogage USB » dans les options Android."}
            </p>
          </div>

          <div className="rounded-md border border-borderSubtle bg-canvas p-3.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-xs font-semibold text-ink">
                <Gamepad2 className="h-4 w-4 text-accent" />
                2. Jeu en espagnol
              </span>
              <CheckCircle2 className="h-4 w-4 text-inkMuted" />
            </div>
            <p className="text-xs text-inkMuted">
              Ouvre Clash Royale en <strong>espagnol</strong> sur l'accueil Merge Tactics (bouton{" "}
              <strong>Batalla</strong> visible).
            </p>
          </div>

          <div className="rounded-md border border-borderSubtle bg-canvas p-3.5 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-2 text-xs font-semibold text-ink">
                <Sparkles className="h-4 w-4 text-accent" />
                3. Réactivité
              </span>
              {fastItem?.ok ? (
                <CheckCircle2 className="h-4 w-4 text-statusOk" />
              ) : (
                <AlertCircle className="h-4 w-4 text-statusWarn" />
              )}
            </div>
            <p className="text-xs text-inkMuted">
              {fastItem?.ok
                ? "Mode fluide activé : lecture rapide de l'écran et achats instantanés."
                : "Mode standard actif (fonctionnel, légèrement plus lent entre les actions)."}
            </p>
          </div>
        </div>
      </Card>

      {/* Friendly Summary & Last 5 Matches */}
      <div className="grid grid-cols-1 gap-4 md:grid-cols-12">
        <div className="grid grid-cols-3 gap-3 md:col-span-5 md:grid-cols-1">
          <Card className="p-4 flex items-center justify-between">
            <div>
              <div className="text-xs text-inkMuted">Parties jouées</div>
              <div className="mt-0.5 text-2xl font-semibold text-ink tabular-nums">{played}</div>
            </div>
            <Trophy className="h-5 w-5 text-inkMuted" />
          </Card>

          <Card className="p-4 flex items-center justify-between">
            <div>
              <div className="text-xs text-inkMuted">Victoires (Top 2)</div>
              <div className="mt-0.5 text-2xl font-semibold text-accent tabular-nums">{top2Pct}%</div>
              <div className="text-[11px] text-inkMuted">{top1Count} Top 1 · {top2Count} Top 2</div>
            </div>
          </Card>

          <Card className="p-4 flex items-center justify-between">
            <div>
              <div className="text-xs text-inkMuted">Série Top 2 actuelle</div>
              <div className="mt-0.5 text-2xl font-semibold text-statusOk tabular-nums">{streak}</div>
            </div>
          </Card>
        </div>

        <Card className="p-4 md:col-span-7 flex flex-col">
          <div className="mb-3 flex items-center justify-between">
            <h2 className="text-sm font-semibold text-ink">Tes dernières parties</h2>
            <span className="text-xs text-inkMuted">5 plus récentes</span>
          </div>

          {history.length === 0 ? (
            <div className="flex flex-1 items-center justify-center rounded-md border border-dashed border-borderSubtle py-8 text-xs text-inkMuted">
              Tes résultats apparaîtront ici automatiquement après la première partie.
            </div>
          ) : (
            <div className="divide-y divide-borderSubtle/60">
              {history.slice(0, 5).map((m) => {
                const badge = placeLabel(m.place);
                return (
                  <div key={m.id} className="flex items-center justify-between py-2.5 text-xs">
                    <div className="flex items-center gap-3">
                      <span className={`rounded border px-2 py-0.5 font-semibold ${badge.cls}`}>
                        {badge.text}
                      </span>
                      <span className="text-ink">{m.round}</span>
                      <span className="text-inkMuted tabular-nums">{formatMatchDur(m.duration_s)}</span>
                    </div>
                    <span className="font-mono text-[11px] text-inkMuted tabular-nums">
                      {m.timestamp}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </Card>
      </div>

      {/* Clean v1.0.0 footer */}
      <div className="flex items-center justify-between px-1 pt-1 text-[11px] text-inkMuted">
        <span>Merge Tactics Control v1.0.0 · 100 % local (aucune donnée envoyée)</span>
        <button
          type="button"
          onClick={onOpenDevMode}
          className="inline-flex items-center gap-1.5 text-inkMuted hover:text-accent transition-colors"
        >
          <Lock className="h-3.5 w-3.5" />
          Mode Développeur protégé (Ctrl+Shift+D)
        </button>
      </div>
    </div>
  );
}
