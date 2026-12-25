import type { ReactNode } from "react";

interface CardProps {
  children: ReactNode;
  className?: string;
}

export function Card({ children, className = "" }: CardProps) {
  return (
    <div className={`rounded-lg border border-borderSubtle bg-surface ${className}`}>
      {children}
    </div>
  );
}

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "danger" | "warn" | "ghost";
  size?: "sm" | "md" | "lg";
}

export function Button({
  variant = "secondary",
  size = "md",
  className = "",
  disabled,
  ...props
}: ButtonProps) {
  const base =
    "inline-flex items-center justify-center gap-2 rounded-md font-medium transition-colors focus:outline-none focus:ring-1 focus:ring-accent/60 disabled:opacity-45 disabled:pointer-events-none";
  const variants: Record<NonNullable<ButtonProps["variant"]>, string> = {
    primary: "bg-accent text-canvas hover:bg-accent/90",
    secondary: "bg-surfaceHover text-ink border border-borderSubtle hover:bg-borderSubtle/60",
    danger: "bg-statusErr/15 text-statusErr border border-statusErr/40 hover:bg-statusErr/25",
    warn: "bg-statusWarn/15 text-statusWarn border border-statusWarn/40 hover:bg-statusWarn/25",
    ghost: "text-inkMuted hover:text-ink hover:bg-surfaceHover",
  };
  const sizes: Record<NonNullable<ButtonProps["size"]>, string> = {
    sm: "h-7 px-2.5 text-xs",
    md: "h-9 px-3.5 text-sm",
    lg: "h-10 px-4 text-sm font-semibold",
  };
  return (
    <button
      disabled={disabled}
      className={`${base} ${variants[variant]} ${sizes[size]} ${className}`}
      {...props}
    />
  );
}

interface SwitchProps {
  checked: boolean;
  onChange: (next: boolean) => void;
  label: string;
  description?: string;
}

export function SwitchRow({ checked, onChange, label, description }: SwitchProps) {
  return (
    <label className="flex items-center justify-between gap-4 py-2 cursor-pointer select-none">
      <div>
        <div className="text-sm text-ink font-medium">{label}</div>
        {description && <div className="text-xs text-inkMuted">{description}</div>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        onClick={() => onChange(!checked)}
        className={`relative inline-flex h-5 w-9 shrink-0 items-center rounded-full border transition-colors ${
          checked
            ? "bg-accent/90 border-accent"
            : "bg-canvas border-borderSubtle"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 transform rounded-full bg-white transition-transform ${
            checked ? "translate-x-4" : "translate-x-0.5"
          }`}
        />
      </button>
    </label>
  );
}
