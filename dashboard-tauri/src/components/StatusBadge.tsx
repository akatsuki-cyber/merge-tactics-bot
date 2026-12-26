import type { BotRunState } from "../lib/types";

const CONFIG: Record<BotRunState, { label: string; dot: string; pill: string }> = {
  running: {
    label: "En cours",
    dot: "bg-statusOk",
    pill: "border-statusOk/35 bg-statusOk/15 text-statusOk",
  },
  paused: {
    label: "En pause",
    dot: "bg-statusWarn",
    pill: "border-statusWarn/35 bg-statusWarn/15 text-statusWarn",
  },
  stopped: {
    label: "Prêt",
    dot: "bg-inkMuted/80",
    pill: "border-white/10 bg-white/5 text-inkMuted",
  },
  error: {
    label: "Erreur",
    dot: "bg-statusErr",
    pill: "border-statusErr/35 bg-statusErr/15 text-statusErr",
  },
};

export function StatusBadge({
  state,
  compact = false,
  stoppedLabel,
  labels,
}: {
  state: BotRunState;
  compact?: boolean;
  stoppedLabel?: string;
  labels?: Partial<Record<BotRunState, string>>;
}) {
  const c = CONFIG[state];
  const label =
    state === "stopped" && stoppedLabel
      ? stoppedLabel
      : labels?.[state] ?? c.label;
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border font-medium whitespace-nowrap ${c.pill} ${
        compact ? "px-2 py-0.5 text-[11px]" : "px-2.5 py-0.5 text-xs"
      }`}
    >
      <span
        className={`h-1.5 w-1.5 rounded-full shrink-0 ${c.dot} ${
          state === "running" ? "animate-pulse" : ""
        }`}
      />
      {label}
    </span>
  );
}
