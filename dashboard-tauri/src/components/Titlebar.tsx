import { Minus, Square, X, Shield } from "lucide-react";
import { getCurrentWindow } from "@tauri-apps/api/window";
import { isTauriRuntime } from "../lib/tauri";

export function Titlebar() {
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
        <span className="rounded border border-borderSubtle bg-surface px-1.5 py-0.5 text-[10px] uppercase tracking-wider text-inkMuted">
          Prototype S12
        </span>
      </div>

      <div className="flex items-center">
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
