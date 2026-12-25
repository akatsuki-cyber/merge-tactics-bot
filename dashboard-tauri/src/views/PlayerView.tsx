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
  Code2,
} from "lucide-react";
import type {
  BotConfig,
  BotStatusPayload,
  MatchRecord,
  PrereqItem,
} from "../lib/types";
import { Button, Card } from "../components/ui/Primitives";
import { StatusBadge } from "../components/StatusBadge";

interface PlayerViewProps {
  status: BotStatusPayload;
  config: BotConfig;
  prereqs: PrereqItem[];
  history: MatchRecord[];
  busy: boolean;
  errorBanner: string | null;
  onMatchesChange: (n: number) => void;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onRefreshPrereqs: () => void;
  onOpenDevMode: () => void;
}

const MATCH_PRESETS: Array<{ label: string; value: number }> = [
  { label: "1 partie", value: 1 },
  { label: "3 parties", value: 3 },
  { label: "5 parties", value: 5 },
  { label: "10 parties", value: 10 },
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

export function PlayerView({
  status,
  config,
  prereqs,
  history,
  busy,
  errorBanner,
  onMatchesChange,
  onStart,
  onPause,
  onResume,
  onStop,
  onRefreshPrereqs,
  onOpenDevMode,
}: PlayerViewProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());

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
  const appReady = Boolean((scriptItem?.ok ?? true) && (pythonItem?.ok ?? true));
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
      : allReady
      ? "Tout est prêt pour jouer"
      : "Branche ta tablette ou ton téléphone";

  const elapsed =
    status.started_at_ms && isActive ? formatTimer(nowMs - status.started_at_ms) : null;

  return (
    <div className="mx-auto max-w-4xl space-y-5 py-2">
      {/* Hero Launch Card */}
      <Card className="p-6">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="space-y-1.5">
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
              {isActive
                ? "Tu peux laisser la tablette posée : le bot gère les achats, les fusions et le placement automatiquement."
                : "Choisis le nombre de parties à jouer puis clique sur Lancer. La résolution de ton écran sera restaurée automatiquement à la fin."}
            </p>
          </div>

          <div className="flex items-center gap-2.5">
            {!isActive ? (
              <Button
                variant="primary"
                size="lg"
                disabled={busy}
                onClick={onStart}
                className="h-11 px-6 text-sm font-semibold"
              >
                <Play className="h-4 w-4 fill-current" />
                Lancer le bot
              </Button>
            ) : isPaused ? (
              <Button
                variant="primary"
                size="lg"
                disabled={busy}
                onClick={onResume}
                className="h-11 px-5"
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
                className="h-11 px-5"
              >
                <Pause className="h-4 w-4" />
                Pause
              </Button>
            )}

            {isActive && (
              <Button
                variant="danger"
                size="lg"
                disabled={busy}
                onClick={onStop}
                className="h-11 px-5"
              >
                <Square className="h-3.5 w-3.5 fill-current" />
                Arrêter
              </Button>
            )}
          </div>
        </div>

        {/* Simple Match Count Selector */}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-borderSubtle pt-4">
          <span className="text-xs font-medium text-inkMuted">Nombre de parties à enchaîner :</span>
          <div className="flex flex-wrap items-center gap-1.5">
            {MATCH_PRESETS.map((preset) => {
              const selected = config.default_matches === preset.value;
              return (
                <button
                  key={preset.value}
                  type="button"
                  disabled={isActive}
                  onClick={() => onMatchesChange(preset.value)}
                  className={`rounded-md border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-50 ${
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
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold text-ink">Avant de commencer (3 vérifications simples)</h2>
          <Button variant="ghost" size="sm" onClick={onRefreshPrereqs}>
            <RefreshCw className="h-3.5 w-3.5" />
            Re-vérifier
          </Button>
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
                ? "Ta tablette / ton téléphone est bien connecté et reconnu."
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

      {/* Subtle footer shortcut to Developer Mode */}
      <div className="flex items-center justify-between px-1 pt-1 text-[11px] text-inkMuted">
        <span>Version prototype · Aucun mot de passe ni donnée envoyée sur Internet</span>
        <button
          type="button"
          onClick={onOpenDevMode}
          className="inline-flex items-center gap-1.5 text-inkMuted hover:text-accent transition-colors"
        >
          <Code2 className="h-3.5 w-3.5" />
          Passer en Mode Développeur (Ctrl+Shift+D)
        </button>
      </div>
    </div>
  );
}
