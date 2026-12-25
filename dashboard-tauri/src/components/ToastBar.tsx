import { CheckCircle2, AlertCircle, Info, X } from "lucide-react";

export interface ToastNotice {
  id: number;
  kind: "ok" | "error" | "info";
  text: string;
}

interface ToastBarProps {
  toast: ToastNotice | null;
  onDismiss: () => void;
}

export function ToastBar({ toast, onDismiss }: ToastBarProps) {
  if (!toast) return null;

  const cls =
    toast.kind === "ok"
      ? "border-statusOk/45 bg-surface text-statusOk"
      : toast.kind === "error"
      ? "border-statusErr/45 bg-surface text-statusErr"
      : "border-accent/45 bg-surface text-accent";

  const Icon =
    toast.kind === "ok" ? CheckCircle2 : toast.kind === "error" ? AlertCircle : Info;

  return (
    <div className="fixed bottom-4 right-4 z-40 max-w-sm">
      <div
        role="status"
        className={`flex items-center gap-2.5 rounded-lg border px-3.5 py-2.5 text-xs shadow-xl ${cls}`}
      >
        <Icon className="h-4 w-4 shrink-0" />
        <span className="text-ink leading-snug">{toast.text}</span>
        <button
          type="button"
          onClick={onDismiss}
          aria-label="Fermer la notification"
          className="ml-1 rounded p-0.5 text-inkMuted hover:bg-surfaceHover hover:text-ink"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
