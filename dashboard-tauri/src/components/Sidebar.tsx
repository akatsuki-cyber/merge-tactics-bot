import { AnimatePresence, motion } from "motion/react";
import {
  Activity,
  Terminal,
  BarChart3,
  Bug,
  Settings,
  FolderOpen,
  Play,
  Pause,
  Square,
  MonitorCheck,
} from "lucide-react";
import type { BotProgressPayload, BotRunState, BusyAction, NavTab } from "../lib/types";
import type { UIStrings } from "../lib/i18n";
import { SPRING_FLUID, SPRING_PILL } from "../lib/motion";
import { StatusBadge } from "./StatusBadge";

interface SidebarProps {
  active: NavTab;
  onSelect: (tab: NavTab) => void;
  botState: BotRunState;
  progress: BotProgressPayload | null;
  busyAction: BusyAction;
  errorCount: number;
  openBugCount: number;
  toTestBugCount: number;
  deviceReady: boolean;
  t: UIStrings;
  onPause: () => void;
  onResume: () => void;
  onStop: () => void;
  onResetScreen: () => void;
  onOpenLogs: () => void;
}

const ITEMS: Array<{
  id: NavTab;
  label: string;
  shortcut: string;
  icon: typeof Activity;
}> = [
  { id: "overview", label: "Vue globale", shortcut: "1", icon: Activity },
  { id: "console", label: "Console live", shortcut: "2", icon: Terminal },
  { id: "history", label: "Historique & Stats", shortcut: "3", icon: BarChart3 },
  { id: "bugs", label: "Historique Bugs", shortcut: "4", icon: Bug },
  { id: "settings", label: "Paramètres", shortcut: "5", icon: Settings },
];

export function Sidebar({
  active,
  onSelect,
  botState,
  progress,
  busyAction,
  errorCount,
  openBugCount,
  toTestBugCount,
  deviceReady,
  t,
  onPause,
  onResume,
  onStop,
  onResetScreen,
  onOpenLogs,
}: SidebarProps) {
  const navLabels: Record<NavTab, string> = {
    overview: t.navOverview,
    console: t.navConsole,
    history: t.navHistory,
    bugs: t.navBugs,
    settings: t.navSettings,
  };
  const bugsTooltip = `${openBugCount} bug(s) ouvert(s) · ${toTestBugCount} à tester au prochain run`;
  const isRunning = botState === "running";
  const isPaused = botState === "paused";
  const isActive = isRunning || isPaused;
  const isBusy = busyAction !== null;

  return (
    <aside className="material-sidebar flex w-56 shrink-0 flex-col justify-between p-3 select-none">
      <div>
        <div className="type-overline px-2.5 pb-2 text-inkMuted/70">Navigation</div>
        <nav className="space-y-0.5" aria-label="Navigation Développeur">
          {ITEMS.map((item) => {
            const Icon = item.icon;
            const isAct = active === item.id;
            const tooltip =
              item.id === "bugs"
                ? `${bugsTooltip} (Ctrl+${item.shortcut})`
                : `${item.label} (Ctrl+${item.shortcut})`;

            return (
              <button
                key={item.id}
                type="button"
                title={tooltip}
                aria-current={isAct ? "page" : undefined}
                onClick={() => onSelect(item.id)}
                className={`press-tactile group relative flex w-full items-center justify-between rounded-inner px-3 py-2 text-[13px] font-medium focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 ${
                  isAct ? "text-ink" : "text-inkMuted hover:text-ink"
                }`}
              >
                {isAct && (
                  <motion.span
                    layoutId="sidebar-active-pill"
                    transition={SPRING_PILL}
                    className="absolute inset-0 rounded-inner bg-white/10 border border-white/10 shadow-card"
                  />
                )}

                <span className="relative z-10 flex items-center gap-2.5 truncate">
                  <Icon
                    className={`h-4 w-4 shrink-0 transition-colors ${
                      isAct ? "text-accent" : "text-inkMuted group-hover:text-ink"
                    }`}
                  />
                  <span className="truncate">{navLabels[item.id]}</span>
                </span>

                <span className="relative z-10 flex items-center gap-1 shrink-0">
                  {item.id === "console" && errorCount > 0 ? (
                    <span
                      title={`${errorCount} erreur(s) dans les logs`}
                      className="rounded-md bg-statusErr/20 border border-statusErr/30 px-1.5 py-0.5 text-[10px] font-mono font-semibold text-statusErr tabular-nums"
                    >
                      {errorCount}
                    </span>
                  ) : item.id === "bugs" && (openBugCount > 0 || toTestBugCount > 0) ? (
                    <>
                      {openBugCount > 0 && (
                        <span
                          title={`${openBugCount} bug(s) ouvert(s)`}
                          className="rounded-md bg-statusErr/20 border border-statusErr/30 px-1.5 py-0.5 text-[10px] font-mono font-semibold text-statusErr tabular-nums"
                        >
                          {openBugCount}
                        </span>
                      )}
                      {toTestBugCount > 0 && (
                        <span
                          title={`${toTestBugCount} bug(s) à tester au prochain run`}
                          className="rounded-md bg-statusWarn/20 border border-statusWarn/30 px-1.5 py-0.5 text-[10px] font-mono text-statusWarn tabular-nums"
                        >
                          {toTestBugCount}
                        </span>
                      )}
                    </>
                  ) : (
                    <span className="opacity-0 group-hover:opacity-65 font-mono text-[10px] text-inkMuted transition-opacity">
                      ^{item.shortcut}
                    </span>
                  )}
                </span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Bottom Live Mini-Status & Quick Utilities */}
      <div className="space-y-2 border-t border-white/[0.06] pt-3">
        <div className="rounded-xl border border-white/[0.07] bg-canvas/70 p-2.5 space-y-2">
          <div className="flex items-center justify-between gap-2">
            <span className="type-overline text-inkMuted">Bot</span>
            <StatusBadge state={botState} compact stoppedLabel="Arrêté" />
          </div>

          <AnimatePresence initial={false}>
            {isActive && (
              <motion.div
                key="sidebar-live-controls"
                initial={{ opacity: 0, height: 0 }}
                animate={{ opacity: 1, height: "auto" }}
                exit={{ opacity: 0, height: 0 }}
                transition={SPRING_FLUID}
                className="overflow-hidden space-y-2"
              >
                {progress && (
                  <div className="flex items-center justify-between text-[11px] font-mono text-inkMuted tabular-nums">
                    <span>
                      {progress.match_total > 0
                        ? `Match ${Math.max(1, progress.match_current)}/${progress.match_total}`
                        : `Match ${Math.max(1, progress.match_current)}`}
                    </span>
                    {progress.round > 0 && <span className="text-ink">R{progress.round}</span>}
                  </div>
                )}

                <div className="grid grid-cols-2 gap-1.5">
                  {isPaused ? (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={onResume}
                      className="press-tactile inline-flex items-center justify-center gap-1 rounded-[8px] border border-accent/40 bg-accent/15 py-1 text-[11px] font-medium text-accent hover:bg-accent/25 disabled:opacity-40"
                    >
                      <Play className="h-3 w-3 fill-current" />
                      Repr.
                    </button>
                  ) : (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={onPause}
                      className="press-tactile inline-flex items-center justify-center gap-1 rounded-[8px] border border-statusWarn/35 bg-statusWarn/15 py-1 text-[11px] font-medium text-statusWarn hover:bg-statusWarn/25 disabled:opacity-40"
                    >
                      <Pause className="h-3 w-3" />
                      Pause
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={onStop}
                    className="press-tactile inline-flex items-center justify-center gap-1 rounded-[8px] border border-statusErr/35 bg-statusErr/15 py-1 text-[11px] font-medium text-statusErr hover:bg-statusErr/25 disabled:opacity-40"
                  >
                    <Square className="h-2.5 w-2.5 fill-current" />
                    Stop
                  </button>
                </div>
              </motion.div>
            )}
          </AnimatePresence>
        </div>

        <div className="space-y-1">
          <button
            type="button"
            disabled={isActive || !deviceReady || isBusy}
            onClick={onResetScreen}
            title="Exécute adb shell wm size reset pour restaurer la résolution de la tablette"
            className="press-tactile flex w-full items-center gap-2 rounded-inner border border-white/[0.07] bg-white/[0.03] px-2.5 py-1.5 text-xs text-inkMuted hover:text-ink hover:bg-white/[0.07] disabled:opacity-40 disabled:pointer-events-none"
          >
            <MonitorCheck className="h-3.5 w-3.5 shrink-0" />
            Restaurer l'écran
          </button>
          <button
            type="button"
            onClick={onOpenLogs}
            className="press-tactile flex w-full items-center gap-2 rounded-inner border border-white/[0.07] bg-white/[0.03] px-2.5 py-1.5 text-xs text-inkMuted hover:text-ink hover:bg-white/[0.07]"
          >
            <FolderOpen className="h-3.5 w-3.5 shrink-0" />
            Flight Recorder / Logs
          </button>
        </div>
      </div>
    </aside>
  );
}
