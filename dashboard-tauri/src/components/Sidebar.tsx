import { Activity, Terminal, BarChart3, Bug, Settings, FolderOpen } from "lucide-react";
import type { BotRunState, NavTab } from "../lib/types";
import { StatusBadge } from "./StatusBadge";

interface SidebarProps {
  active: NavTab;
  onSelect: (tab: NavTab) => void;
  botState: BotRunState;
  errorCount: number;
  openBugCount: number;
  toTestBugCount: number;
  onOpenLogs: () => void;
}

const ITEMS: Array<{ id: NavTab; label: string; icon: typeof Activity }> = [
  { id: "overview", label: "Vue globale", icon: Activity },
  { id: "console", label: "Console live", icon: Terminal },
  { id: "history", label: "Historique & Stats", icon: BarChart3 },
  { id: "bugs", label: "Historique Bugs", icon: Bug },
  { id: "settings", label: "Paramètres", icon: Settings },
];

export function Sidebar({
  active,
  onSelect,
  botState,
  errorCount,
  openBugCount,
  toTestBugCount,
  onOpenLogs,
}: SidebarProps) {
  const bugsTooltip = `${openBugCount} bug(s) ouvert(s) · ${toTestBugCount} à tester au prochain run`;

  return (
    <aside className="flex w-52 shrink-0 flex-col justify-between border-r border-borderSubtle bg-surface/70 p-3">
      <nav className="space-y-1">
        {ITEMS.map((item) => {
          const Icon = item.icon;
          const isAct = active === item.id;
          return (
            <button
              key={item.id}
              type="button"
              title={item.id === "bugs" ? bugsTooltip : undefined}
              onClick={() => onSelect(item.id)}
              className={`flex w-full items-center justify-between rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                isAct
                  ? "bg-accent/15 text-accent border border-accent/30"
                  : "text-inkMuted hover:bg-surfaceHover hover:text-ink border border-transparent"
              }`}
            >
              <span className="flex items-center gap-2.5 truncate">
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </span>

              {item.id === "console" && errorCount > 0 && (
                <span
                  title={`${errorCount} erreur(s) dans les logs`}
                  className="rounded bg-statusErr/20 px-1.5 py-0.5 text-[10px] font-mono text-statusErr tabular-nums"
                >
                  {errorCount}
                </span>
              )}

              {item.id === "bugs" && (openBugCount > 0 || toTestBugCount > 0) && (
                <span className="flex items-center gap-1 shrink-0">
                  {openBugCount > 0 && (
                    <span
                      title={`${openBugCount} bug(s) ouvert(s)`}
                      className="rounded bg-statusErr/20 px-1.5 py-0.5 text-[10px] font-mono font-semibold text-statusErr tabular-nums"
                    >
                      {openBugCount}
                    </span>
                  )}
                  {toTestBugCount > 0 && (
                    <span
                      title={`${toTestBugCount} bug(s) à tester au prochain run`}
                      className="rounded bg-statusWarn/20 px-1.5 py-0.5 text-[10px] font-mono text-statusWarn tabular-nums"
                    >
                      {toTestBugCount}
                    </span>
                  )}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      <div className="space-y-2.5 border-t border-borderSubtle pt-3">
        <div className="flex items-center justify-between px-1">
          <span className="text-[11px] uppercase tracking-wider text-inkMuted">Statut</span>
          <StatusBadge state={botState} compact />
        </div>
        <button
          type="button"
          onClick={onOpenLogs}
          className="flex w-full items-center gap-2 rounded-md border border-borderSubtle bg-canvas px-2.5 py-1.5 text-xs text-inkMuted hover:text-ink hover:bg-surfaceHover transition-colors"
        >
          <FolderOpen className="h-3.5 w-3.5" />
          Flight Recorder / Logs
        </button>
      </div>
    </aside>
  );
}
