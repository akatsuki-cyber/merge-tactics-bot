import { AnimatePresence, motion } from "motion/react";
import { CheckCircle2, AlertCircle, Info, X } from "lucide-react";
import { projectMomentum, SPRING_MOMENTUM } from "../lib/motion";

export interface ToastNotice {
  id: number;
  kind: "ok" | "error" | "info";
  text: string;
  action?: {
    label: string;
    onClick: () => void;
  };
}

interface ToastBarProps {
  toasts: ToastNotice[];
  onDismiss: (id: number) => void;
}

/**
 * Apple-style translucent floating toast stack:
 * - Symmetric spring enter/exit with layout reflow
 * - 1:1 direct pointer drag downward with momentum projection to swipe away (§2, §5, §6)
 * - Soft rubber-banding if pulled upward (§9)
 * - Supports inline Undo actions for forgiveness (§16 Agency)
 */
export function ToastBar({ toasts, onDismiss }: ToastBarProps) {
  return (
    <div
      aria-live="polite"
      className="fixed bottom-3.5 left-1/2 -translate-x-1/2 z-50 flex flex-col items-center gap-2 max-w-md w-max pointer-events-none"
    >
      <AnimatePresence mode="popLayout">
        {toasts.map((toast) => {
          const meta =
            toast.kind === "ok"
              ? {
                  border: "border-statusOk/35",
                  bar: "bg-statusOk",
                  iconCls: "text-statusOk",
                  Icon: CheckCircle2,
                }
              : toast.kind === "error"
              ? {
                  border: "border-statusErr/40",
                  bar: "bg-statusErr",
                  iconCls: "text-statusErr",
                  Icon: AlertCircle,
                }
              : {
                  border: "border-accent/35",
                  bar: "bg-accent",
                  iconCls: "text-accent",
                  Icon: Info,
                };

          const Icon = meta.Icon;

          return (
            <motion.div
              key={toast.id}
              layout
              role="status"
              initial={{ opacity: 0, y: 18, scale: 0.94 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 16, scale: 0.95 }}
              transition={SPRING_MOMENTUM}
              drag="y"
              dragConstraints={{ top: 0, bottom: 0 }}
              dragElastic={{ top: 0.12, bottom: 0.65 }}
              onDragEnd={(_, info) => {
                const projected = info.offset.y + projectMomentum(info.velocity.y);
                if (projected > 42) {
                  onDismiss(toast.id);
                }
              }}
              className={`material-pill pointer-events-auto relative flex items-center gap-2.5 overflow-hidden rounded-xl pl-3.5 pr-2.5 py-2 text-xs cursor-grab active:cursor-grabbing select-none ${meta.border}`}
            >
              <span className={`absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r-full ${meta.bar}`} />
              <Icon className={`h-4 w-4 shrink-0 ${meta.iconCls}`} />
              <span className="text-ink leading-snug">{toast.text}</span>
              {toast.action && (
                <button
                  type="button"
                  onClick={() => {
                    toast.action?.onClick();
                    onDismiss(toast.id);
                  }}
                  className="press-tactile ml-1 rounded-md bg-accent/20 border border-accent/35 px-2 py-0.5 text-[11px] font-semibold text-accent hover:bg-accent/30"
                >
                  {toast.action.label}
                </button>
              )}
              <button
                type="button"
                onClick={() => onDismiss(toast.id)}
                aria-label="Fermer la notification"
                className="press-tactile ml-0.5 rounded-md p-1 text-inkMuted hover:bg-white/10 hover:text-ink"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </motion.div>
          );
        })}
      </AnimatePresence>
    </div>
  );
}
