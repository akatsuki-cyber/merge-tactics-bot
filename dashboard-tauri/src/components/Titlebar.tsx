import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Minus,
  Square,
  Copy,
  X,
  Shield,
  Lock,
  User,
  Sun,
  Moon,
  Monitor,
  PictureInPicture2,
  Eye,
} from "lucide-react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { isTauriRuntime } from "../lib/tauri";
import { SPRING_PILL } from "../lib/motion";
import { SegmentedControl } from "./ui/Primitives";
import type { UIStrings } from "../lib/i18n";
import type {
  AppLanguage,
  BotProgressPayload,
  BotRunState,
  PlayerTab,
  ThemeMode,
} from "../lib/types";

interface TitlebarProps {
  devMode: boolean;
  playerTab: PlayerTab;
  botState: BotRunState;
  startedAtMs: number | null;
  progress: BotProgressPayload | null;
  theme: ThemeMode;
  language: AppLanguage;
  t: UIStrings;
  onSelectPlayerTab: (tab: PlayerTab) => void;
  onToggleDevMode: () => void;
  onCycleTheme: () => void;
  onCycleLanguage: () => void;
  onEnterFocusPill: () => void;
  onEnterCoachHud: () => void;
}

function formatCompactElapsed(ms: number): string {
  const sec = Math.max(0, Math.floor(ms / 1000));
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

export function Titlebar({
  devMode,
  playerTab,
  botState,
  startedAtMs,
  progress,
  theme,
  language,
  t,
  onSelectPlayerTab,
  onToggleDevMode,
  onCycleTheme,
  onCycleLanguage,
  onEnterFocusPill,
  onEnterCoachHud,
}: TitlebarProps) {
  const [maximized, setMaximized] = useState(false);
  const [nowMs, setNowMs] = useState(() => Date.now());

  useEffect(() => {
    if (botState !== "running") return;
    setNowMs(Date.now());
    const id = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(id);
  }, [botState]);

  useEffect(() => {
    if (!isTauriRuntime()) return;
    const win = getCurrentWindow();
    win
      .isMaximized()
      .then(setMaximized)
      .catch(() => {});
    let unlisten: (() => void) | undefined;
    win
      .onResized(() => {
        win
          .isMaximized()
          .then(setMaximized)
          .catch(() => {});
      })
      .then((fn) => {
        unlisten = fn;
      })
      .catch(() => {});
    return () => {
      if (unlisten) unlisten();
    };
  }, []);

  const onMinimize = () => {
    if (isTauriRuntime()) getCurrentWindow().minimize().catch(() => {});
  };
  const onToggleMax = () => {
    if (!isTauriRuntime()) return;
    const win = getCurrentWindow();
    win
      .toggleMaximize()
      .then(() => win.isMaximized().then(setMaximized))
      .catch(() => {});
  };
  const onClose = () => {
    if (isTauriRuntime()) getCurrentWindow().close().catch(() => {});
  };

  const isActive = botState === "running" || botState === "paused";
  const matchLabel =
    progress && progress.match_total > 0
      ? `P${Math.max(1, progress.match_current)}/${progress.match_total}`
      : progress && progress.match_current > 0
      ? `P${progress.match_current}`
      : null;

  const elapsed = startedAtMs && isActive ? formatCompactElapsed(nowMs - startedAtMs) : null;

  const themeTitle =
    theme === "dark"
      ? "Thème : Sombre (cliquer pour Clair)"
      : theme === "light"
      ? "Thème : Clair (cliquer pour Auto Windows)"
      : "Thème : Système Windows (cliquer pour Sombre)";

  return (
    <header
      data-tauri-drag-region
      className="material-chrome relative z-30 flex h-11 shrink-0 items-center justify-between px-3.5 select-none"
    >
      {/* Left: Brand Identity */}
      <div data-tauri-drag-region className="flex items-center gap-2.5 text-xs">
        <div
          data-tauri-drag-region
          className="flex h-6 w-6 items-center justify-center rounded-[7px] border border-accent/35 bg-accent/15 text-accent"
        >
          <Shield className="h-3.5 w-3.5" />
        </div>
        <span data-tauri-drag-region className="font-semibold text-ink tracking-[-0.015em]">
          Merge Tactics Control
        </span>
        <span className="rounded-[6px] border border-white/10 bg-white/5 px-1.5 py-0.5 font-mono text-[10px] text-inkMuted">
          v2.0
        </span>
        <span
          className={`hidden md:inline-flex rounded-[6px] border px-1.5 py-0.5 text-[10px] font-medium tracking-[0.04em] uppercase ${
            devMode
              ? "border-accent/35 bg-accent/15 text-accent"
              : "border-white/10 bg-white/5 text-inkMuted"
          }`}
        >
          {devMode ? t.devTag : t.seasonTag}
        </span>
      </div>

      {/* Center: 3-Pillar Player Navigation OR Dev Live Activity Pill */}
      <div className="absolute left-1/2 top-1/2 -translate-x-1/2 -translate-y-1/2 hidden sm:flex items-center gap-2">
        {!devMode ? (
          <SegmentedControl
            options={[
              { value: "pilot" as PlayerTab, label: t.tabPilot },
              { value: "lab" as PlayerTab, label: t.tabLab },
              { value: "autopsy" as PlayerTab, label: t.tabAutopsy },
            ]}
            value={playerTab}
            onChange={onSelectPlayerTab}
            layoutId="titlebar-player-tabs"
            tone="accent"
          />
        ) : null}

        <AnimatePresence>
          {isActive && (
            <motion.div
              key="live-pill"
              initial={{ opacity: 0, scale: 0.88, y: -4 }}
              animate={{ opacity: 1, scale: 1, y: 0 }}
              exit={{ opacity: 0, scale: 0.9, y: -4 }}
              transition={SPRING_PILL}
              className={`pointer-events-none inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-[11px] font-medium shadow-card ${
                botState === "running"
                  ? "border-statusOk/35 bg-statusOk/15 text-statusOk"
                  : "border-statusWarn/35 bg-statusWarn/15 text-statusWarn"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  botState === "running" ? "bg-statusOk animate-pulse" : "bg-statusWarn"
                }`}
              />
              {devMode && (
                <span>{botState === "running" ? t.sessionActive : t.sessionPaused}</span>
              )}
              {matchLabel && (
                <span className="font-mono text-[10px] opacity-90 tabular-nums">{matchLabel}</span>
              )}
              {progress && progress.round > 0 && (
                <span className="font-mono text-[10px] opacity-90 tabular-nums">
                  R{progress.round}
                </span>
              )}
              {elapsed && (
                <span className="font-mono text-[10px] opacity-80 tabular-nums">· {elapsed}</span>
              )}
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* Right: Coach HUD, Focus Pill, Theme, Lang, Mode Switch + Native Controls */}
      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={onEnterCoachHud}
          title={`${t.coachBtn} — HUD flottant 0-clic toujours au premier plan`}
          className="press-tactile inline-flex h-7 items-center gap-1 rounded-[7px] border border-white/10 bg-white/5 px-2 text-[11px] font-medium text-inkMuted hover:text-ink hover:bg-white/10"
        >
          <Eye className="h-3 w-3 text-accent" />
          <span className="hidden xl:inline">HUD</span>
        </button>

        <button
          type="button"
          onClick={onEnterFocusPill}
          title={`${t.focusPillBtn} — fenêtre compacte toujours au premier plan`}
          className="press-tactile inline-flex h-7 items-center gap-1 rounded-[7px] border border-white/10 bg-white/5 px-2 text-[11px] font-medium text-inkMuted hover:text-ink hover:bg-white/10"
        >
          <PictureInPicture2 className="h-3 w-3" />
          <span className="hidden xl:inline">{t.focusPillBtn}</span>
        </button>

        <button
          type="button"
          onClick={onCycleTheme}
          title={themeTitle}
          aria-label={themeTitle}
          className="press-tactile flex h-7 w-7 items-center justify-center rounded-[7px] border border-white/10 bg-white/5 text-inkMuted hover:text-ink hover:bg-white/10"
        >
          {theme === "dark" ? (
            <Moon className="h-3.5 w-3.5" />
          ) : theme === "light" ? (
            <Sun className="h-3.5 w-3.5" />
          ) : (
            <Monitor className="h-3.5 w-3.5" />
          )}
        </button>

        <button
          type="button"
          onClick={onCycleLanguage}
          title="Langue de l'interface (FR / EN / ES)"
          className="press-tactile flex h-7 items-center justify-center rounded-[7px] border border-white/10 bg-white/5 px-1.5 font-mono text-[10px] font-semibold uppercase text-inkMuted hover:text-ink hover:bg-white/10"
        >
          {language}
        </button>

        <button
          type="button"
          onClick={onToggleDevMode}
          title={
            devMode
              ? "Revenir au Mode Joueur et verrouiller (Ctrl+Shift+D)"
              : "Ouvrir le Mode Développeur protégé (Ctrl+Shift+D)"
          }
          className={`press-tactile mr-1.5 inline-flex h-7 items-center gap-1.5 rounded-[7px] border px-2.5 text-[11px] font-medium ${
            devMode
              ? "border-accent/40 bg-accent/15 text-accent hover:bg-accent/20"
              : "border-white/10 bg-white/5 text-inkMuted hover:text-ink hover:bg-white/10"
          }`}
        >
          {devMode ? (
            <>
              <User className="h-3 w-3" />
              {t.playerModeBtn}
            </>
          ) : (
            <>
              <Lock className="h-3 w-3" />
              {t.devModeBtn}
            </>
          )}
        </button>

        <div className="flex items-center -mr-3.5">
          <button
            type="button"
            onClick={onMinimize}
            aria-label="Réduire"
            className="flex h-11 w-10 items-center justify-center text-inkMuted hover:bg-white/10 hover:text-ink transition-colors"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
          <button
            type="button"
            onClick={onToggleMax}
            aria-label={maximized ? "Restaurer" : "Agrandir"}
            className="flex h-11 w-10 items-center justify-center text-inkMuted hover:bg-white/10 hover:text-ink transition-colors"
          >
            {maximized ? <Copy className="h-3 w-3" /> : <Square className="h-3 w-3" />}
          </button>
          <button
            type="button"
            onClick={onClose}
            aria-label="Fermer"
            className="flex h-11 w-10 items-center justify-center text-inkMuted hover:bg-statusErr hover:text-white transition-colors"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
}
