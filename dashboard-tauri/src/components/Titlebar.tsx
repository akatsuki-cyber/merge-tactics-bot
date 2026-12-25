import { Minus, Square, X, Shield, Code2, User } from "lucide-react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { isTauriRuntime } from "../lib/tauri";

interface TitlebarProps {
  devMode: boolean;
  onToggleDevMode: () => void;
}

export function Titlebar({ devMode, onToggleDevMode }: TitlebarProps) {
  const onMinimize = () => {
    if (isTauriRuntime()) getCurrentWindow().minimize().catch(() => {});
  };
  const onToggleMax = () => {
    if (isTauriRuntime()) getCurrentWindow().toggleMaximize().catch(() => {});
  };
  const onClose = () => {
    if (isTauriRuntime()) getCurrentWindow().close().catch(() => {});
  };

  return (
    <header
      data-tauri-drag-region
      className="flex h-9 shrink-0 items-center justify-between border-b border-borderSubtle bg-canvas px-3 select-none"
    >
      <div data-tauri-drag-region className="flex items-center gap-2 text-xs text-inkMuted">
        <Shield className="h-3.5 w-3.5 text-accent" />
        <span className="font-semibold text-ink tracking-tight">Merge Tactics Control</span>
        <span className="rounded border border-borderSubtle bg-surface px-1.5 py-0.5 font-mono text-[10px] text-inkMuted">
          v1.0
        </span>
        <span className="rounded border border-borderSubtle bg-surface px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-inkMuted">
          {devMode ? "Mode Développeur" : "Saison 12"}
        </span>
      </div>

      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={onToggleDevMode}
          title="Basculer Mode Joueur / Mode Développeur (Ctrl+Shift+D)"
          className={`mr-1.5 inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
            devMode
              ? "border-accent/45 bg-accent/15 text-accent hover:bg-accent/25"
              : "border-borderSubtle bg-surface text-inkMuted hover:text-ink hover:bg-surfaceHover"
          }`}
        >
          {devMode ? (
            <>
              <User className="h-3 w-3" />
              Mode Joueur
            </>
          ) : (
            <>
              <Code2 className="h-3 w-3" />
              Mode Dev
            </>
          )}
        </button>

        <button
          type="button"
          onClick={onMinimize}
          aria-label="Réduire"
          className="flex h-9 w-10 items-center justify-center text-inkMuted hover:bg-surfaceHover hover:text-ink transition-colors"
        >
          <Minus className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          onClick={onToggleMax}
          aria-label="Agrandir"
          className="flex h-9 w-10 items-center justify-center text-inkMuted hover:bg-surfaceHover hover:text-ink transition-colors"
        >
          <Square className="h-3 w-3" />
        </button>
        <button
          type="button"
          onClick={onClose}
          aria-label="Fermer"
          className="flex h-9 w-10 items-center justify-center text-inkMuted hover:bg-statusErr hover:text-white transition-colors"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    </header>
  );
}
