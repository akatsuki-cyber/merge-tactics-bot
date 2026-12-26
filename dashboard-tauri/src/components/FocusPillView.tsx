import { useEffect, useState } from "react";
import { Play, Pause, Square, Maximize2, Heart, Shield } from "lucide-react";
import type { BotProgressPayload, BotStatusPayload, BusyAction } from "../lib/types";
import type { UIStrings } from "../lib/i18n";

interface FocusPillViewProps {
  status: BotStatusPayload;
  progress: BotProgressPayload | null;
  busyAction: BusyAction;
  t: UIStrings;
  onStart: () => void;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onExpand: () => void;
}

function fmtElapsed(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function FocusPillView({
  status,
  progress,
  busyAction,
  t,
  onStart,
  onPause,
  onResume,
  onStop,
  onExpand,
}: FocusPillViewProps) {
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (status.state !== "running") return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [status.state]);

  const isRunning = status.state === "running";
  const isPaused = status.state === "paused";
  const isActive = isRunning || isPaused;
  const isBusy = busyAction !== null;

  const elapsed = status.started_at_ms && isActive ? fmtElapsed(nowMs - status.started_at_ms) : null;
  const matchTxt =
    progress && progress.match_total > 0
      ? `P${Math.max(1, progress.match_current)}/${progress.match_total}`
      : progress && progress.match_current > 0
      ? `P${progress.match_current}`
      : null;

  const dotCls = isRunning
    ? "bg-statusOk animate-pulse"
    : isPaused
    ? "bg-statusWarn"
    : status.state === "error"
    ? "bg-statusErr"
    : "bg-inkMuted";

  return (
    <div
      data-tauri-drag-region
      className="app-canvas-bg flex h-screen w-screen items-center justify-between gap-2.5 px-3 select-none border border-accent/35"
    >
      {/* Left draggable status telemetry */}
      <div data-tauri-drag-region className="flex items-center gap-2 min-w-0 text-xs">
        <div
          data-tauri-drag-region
          className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg border border-accent/35 bg-accent/15 text-accent"
        >
          <Shield className="h-3.5 w-3.5" />
        </div>
        <span className={`h-2 w-2 shrink-0 rounded-full ${dotCls}`} />
        <div data-tauri-drag-region className="flex items-center gap-1.5 truncate font-mono tabular-nums">
          <span className="font-sans font-semibold text-ink">
            {isRunning ? t.sessionActive : isPaused ? t.sessionPaused : t.statusReady}
          </span>
          {matchTxt && <span className="text-accent font-semibold">{matchTxt}</span>}
          {progress && progress.round > 0 && <span className="text-ink">R{progress.round}</span>}
          {progress?.hp != null && (
            <span className="inline-flex items-center gap-0.5 text-ink">
              <Heart className="h-3 w-3 text-statusErr fill-statusErr/30" />
              {progress.hp}
            </span>
          )}
          {elapsed && <span className="text-inkMuted">· {elapsed}</span>}
        </div>
      </div>

      {/* Right instant action buttons */}
      <div className="flex items-center gap-1 shrink-0">
        {!isActive ? (
          <button
            type="button"
            disabled={isBusy}
            onClick={onStart}
            title={t.launchBtn}
            className="press-tactile flex h-8 w-8 items-center justify-center rounded-lg bg-accent text-canvas disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
          </button>
        ) : isPaused ? (
          <button
            type="button"
            disabled={isBusy}
            onClick={onResume}
            title={t.resumeBtn}
            className="press-tactile flex h-8 w-8 items-center justify-center rounded-lg bg-accent text-canvas disabled:opacity-40"
          >
            <Play className="h-3.5 w-3.5 fill-current" />
          </button>
        ) : (
          <button
            type="button"
            disabled={isBusy}
            onClick={onPause}
            title={t.pauseBtn}
            className="press-tactile flex h-8 w-8 items-center justify-center rounded-lg border border-statusWarn/40 bg-statusWarn/15 text-statusWarn disabled:opacity-40"
          >
            <Pause className="h-3.5 w-3.5" />
          </button>
        )}

        <button
          type="button"
          disabled={!isActive || isBusy}
          onClick={onStop}
          title={`${t.stopBtn} (Ctrl+Alt+X)`}
          className="press-tactile flex h-8 w-8 items-center justify-center rounded-lg border border-statusErr/35 bg-statusErr/15 text-statusErr disabled:opacity-35"
        >
          <Square className="h-3 w-3 fill-current" />
        </button>

        <button
          type="button"
          onClick={onExpand}
          title={t.expandBtn}
          className="press-tactile flex h-8 w-8 items-center justify-center rounded-lg border border-white/10 bg-surfaceElevated text-ink hover:bg-surfaceHover"
        >
          <Maximize2 className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
