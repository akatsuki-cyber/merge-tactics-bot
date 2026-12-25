import { useState, type ReactNode } from "react";
import { motion } from "motion/react";
import { Loader2 } from "lucide-react";
import { SPRING_PILL, SPRING_SNAPPY } from "../../lib/motion";

interface CardProps {
  children: ReactNode;
  className?: string;
}

export function Card({ children, className = "" }: CardProps) {
  return (
    <div className={`material-card rounded-2xl ${className}`}>
      {children}
    </div>
  );
}

/**
 * macOS System Settings-style grouped surface:
 * single concentric outer radius (16px) with hairline dividers instead of nested boxes.
 */
export function InsetGroup({ children, className = "" }: CardProps) {
  return (
    <div
      className={`material-card rounded-2xl overflow-hidden divide-y divide-white/[0.06] ${className}`}
    >
      {children}
    </div>
  );
}

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "danger" | "warn" | "ghost" | "success";
  size?: "sm" | "md" | "lg";
  loading?: boolean;
}

export function Button({
  variant = "secondary",
  size = "md",
  loading = false,
  className = "",
  disabled,
  children,
  ...props
}: ButtonProps) {
  const isDisabled = disabled || loading;

  const base =
    "press-tactile inline-flex items-center justify-center gap-2 rounded-inner font-medium select-none focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/70 focus-visible:ring-offset-1 focus-visible:ring-offset-canvas disabled:pointer-events-none";

  const variants: Record<NonNullable<ButtonProps["variant"]>, string> = {
    primary:
      "bg-accent text-canvas font-semibold shadow-glowAccent hover:bg-accent/90 disabled:bg-white/10 disabled:text-inkMuted disabled:border disabled:border-white/10 disabled:shadow-none",
    success:
      "bg-statusOk/15 text-statusOk border border-statusOk/35 hover:bg-statusOk/25 disabled:opacity-40",
    secondary:
      "bg-surfaceElevated text-ink border border-white/10 hover:bg-surfaceHover hover:border-white/15 disabled:opacity-40",
    danger:
      "bg-statusErr/15 text-statusErr border border-statusErr/35 hover:bg-statusErr/25 hover:border-statusErr/50 disabled:opacity-35",
    warn:
      "bg-statusWarn/15 text-statusWarn border border-statusWarn/35 hover:bg-statusWarn/25 hover:border-statusWarn/55 disabled:opacity-35",
    ghost:
      "text-inkMuted border border-transparent hover:text-ink hover:bg-white/5 disabled:opacity-40",
  };

  const sizes: Record<NonNullable<ButtonProps["size"]>, string> = {
    sm: "h-7 px-2.5 text-xs",
    md: "h-9 px-3.5 text-sm",
    lg: "h-10 px-4 text-sm font-semibold",
  };

  return (
    <button
      disabled={isDisabled}
      className={`${base} ${variants[variant]} ${sizes[size]} ${className}`}
      {...props}
    >
      {loading && <Loader2 className="h-3.5 w-3.5 animate-spin shrink-0" />}
      {children}
    </button>
  );
}

export interface SegmentOption<T extends string | number> {
  value: T;
  label: ReactNode;
  badge?: ReactNode;
  title?: string;
}

interface SegmentedControlProps<T extends string | number> {
  options: Array<SegmentOption<T>>;
  value: T;
  onChange: (next: T) => void;
  layoutId: string;
  disabled?: boolean;
  tone?: "neutral" | "accent";
  size?: "xs" | "sm";
  className?: string;
}

/**
 * Apple Segmented Control with an interruptible critically-damped sliding spring pill.
 */
export function SegmentedControl<T extends string | number>({
  options,
  value,
  onChange,
  layoutId,
  disabled = false,
  tone = "neutral",
  size = "sm",
  className = "",
}: SegmentedControlProps<T>) {
  const padCls = size === "xs" ? "px-2 py-0.5 text-[11px]" : "px-2.5 py-1 text-xs";

  return (
    <div
      role="radiogroup"
      className={`inline-flex items-center rounded-inner border border-white/10 bg-canvas/85 p-0.5 gap-0.5 ${
        disabled ? "opacity-55 pointer-events-none" : ""
      } ${className}`}
    >
      {options.map((opt) => {
        const selected = opt.value === value;
        return (
          <button
            key={String(opt.value)}
            type="button"
            role="radio"
            aria-checked={selected}
            disabled={disabled}
            title={opt.title}
            onClick={() => onChange(opt.value)}
            className={`press-tactile relative inline-flex items-center justify-center gap-1.5 rounded-[8px] font-medium select-none focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/60 ${padCls} ${
              selected
                ? tone === "accent"
                  ? "text-accent"
                  : "text-ink"
                : "text-inkMuted hover:text-ink"
            }`}
          >
            {selected && (
              <motion.span
                layoutId={layoutId}
                transition={SPRING_PILL}
                className={`absolute inset-0 rounded-[8px] ${
                  tone === "accent"
                    ? "bg-accent/15 border border-accent/40 shadow-sm"
                    : "bg-surfaceElevated border border-white/10 shadow-card"
                }`}
              />
            )}
            <span className="relative z-10 inline-flex items-center gap-1.5">
              {opt.label}
              {opt.badge !== undefined && opt.badge}
            </span>
          </button>
        );
      })}
    </div>
  );
}

interface SwitchProps {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
  description?: string;
}

/**
 * macOS-grade tactile switch: thumb subtly elongates on pointer-down (instant response §1)
 * and springs smoothly across on release.
 */
export function SwitchRow({ checked, onChange, label, description }: SwitchProps) {
  const [pressing, setPressing] = useState(false);

  return (
    <div
      onClick={() => onChange(!checked)}
      onPointerDown={() => setPressing(true)}
      onPointerUp={() => setPressing(false)}
      onPointerLeave={() => setPressing(false)}
      onPointerCancel={() => setPressing(false)}
      className="flex items-center justify-between gap-4 px-4 py-3 cursor-pointer select-none hover:bg-white/[0.025] transition-colors group"
    >
      <div className="min-w-0">
        <div className="text-sm text-ink font-medium">{label}</div>
        {description && (
          <div className="type-caption text-inkMuted mt-0.5">{description}</div>
        )}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        onClick={(e) => {
          e.stopPropagation();
          onChange(!checked);
        }}
        className={`relative inline-flex h-[22px] w-[38px] shrink-0 items-center rounded-full p-[2px] transition-colors duration-200 focus:outline-none focus-visible:ring-2 focus-visible:ring-accent/70 ${
          checked
            ? "bg-statusOk justify-end shadow-[inset_0_1px_1px_rgba(0,0,0,0.2)]"
            : "bg-white/15 justify-start hover:bg-white/20"
        }`}
      >
        <motion.span
          layout
          transition={SPRING_SNAPPY}
          animate={{ width: pressing ? 21 : 18 }}
          className="block h-[18px] rounded-full bg-white shadow-[0_1px_3px_rgba(0,0,0,0.45)]"
        />
      </button>
    </div>
  );
}

export function Kbd({ children }: { children: ReactNode }) {
  return (
    <kbd className="inline-flex items-center rounded-[6px] border border-white/15 bg-white/5 px-1.5 py-0.5 font-mono text-[10px] font-medium text-inkMuted">
      {children}
    </kbd>
  );
}
