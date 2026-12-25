import type { BotRunState } from "../lib/types";

const CONFIG: Record<BotRunState, { label: string; dot: string; pill: string }> = {
  running: {
    label: "En cours",
    dot: "bg-statusOk",
    pill: "border-statusOk/35 bg-statusOk/10 text-statusOk",
  },
  paused: {
    label: "En pause",
    dot: "bg-statusWarn",
    pill: "border-statusWarn/35 bg-statusWarn/10 text-statusWarn",
  },
  stopped: {
    label: "Arrêté",
    dot: "bg-inkMuted",
    pill: "border-borderSubtle bg-surfaceHover text-inkMuted",
  },
  error: {
    label: "Erreur",
    dot: "bg-statusErr",
    pill: "border-statusErr/35 bg-statusErr/10 text-statusErr",
  },
};

export function StatusBadge({ state, compact = false }: { state: BotRunState; compact?: boolean }) {
  const c = CONFIG[state];
  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border font-medium ${c.pill} ${
        compact ? "px-2 py-0.5 text-xs" : "px-3 py-1 text-xs"
      }`}
    >
      <span className={`h-2 w-2 rounded-full ${c.dot} ${state === "running" ? "animate-pulse" : ""}`} />
      {c.label}
    </span>
  );
}
