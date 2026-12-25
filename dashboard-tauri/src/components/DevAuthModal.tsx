import { useEffect, useRef, useState } from "react";
import { Lock, Eye, EyeOff, ShieldCheck, AlertCircle, X } from "lucide-react";
import { Button } from "./ui/Primitives";
import type { AuthVerifyResult } from "../lib/types";

interface DevAuthModalProps {
  open: boolean;
  onClose: () => void;
  onVerify: (password: string) => Promise<AuthVerifyResult>;
  onSuccess: () => void;
}

export function DevAuthModal({ open, onClose, onVerify, onSuccess }: DevAuthModalProps) {
  const [password, setPassword] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [lockedSecs, setLockedSecs] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) {
      setPassword("");
      setShowPw(false);
      setErrorMsg(null);
      return;
    }
    const timer = window.setTimeout(() => inputRef.current?.focus(), 40);
    return () => window.clearTimeout(timer);
  }, [open]);

  useEffect(() => {
    if (lockedSecs <= 0) return;
    const id = window.setInterval(() => {
      setLockedSecs((s) => (s <= 1 ? 0 : s - 1));
    }, 1000);
    return () => window.clearInterval(id);
  }, [lockedSecs]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting || lockedSecs > 0) return;
    setSubmitting(true);
    setErrorMsg(null);
    try {
      const res = await onVerify(password);
      setPassword("");
      if (res.ok) {
        onSuccess();
      } else {
        setErrorMsg(res.message);
        if (res.locked_secs > 0) setLockedSecs(res.locked_secs);
      }
    } catch {
      setErrorMsg("Erreur interne de vérification.");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-[2px]"
      role="dialog"
      aria-modal="true"
      aria-labelledby="dev-auth-title"
    >
      <div className="w-full max-w-md rounded-lg border border-borderStrong bg-surface p-5 shadow-2xl">
        <div className="flex items-start justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-md border border-accent/30 bg-accent/10 text-accent">
              <Lock className="h-4 w-4" />
            </div>
            <div>
              <h2 id="dev-auth-title" className="text-sm font-semibold text-ink">
                Accès Mode Développeur
              </h2>
              <p className="text-xs text-inkMuted">
                Saisis le mot de passe pour ouvrir la console, les bugs et la configuration.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            aria-label="Fermer"
            className="rounded p-1 text-inkMuted hover:bg-surfaceHover hover:text-ink"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-3" autoComplete="off">
          <div>
            <label htmlFor="dev-pw-input" className="mb-1.5 block text-xs font-medium text-inkMuted">
              Mot de passe développeur
            </label>
            <div className="relative">
              <input
                ref={inputRef}
                id="dev-pw-input"
                type={showPw ? "text" : "password"}
                value={password}
                maxLength={64}
                autoComplete="off"
                spellCheck={false}
                disabled={submitting || lockedSecs > 0}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Mot de passe..."
                className="h-10 w-full rounded-md border border-borderSubtle bg-canvas pl-3 pr-10 font-mono text-sm text-ink placeholder:text-inkMuted/60 focus:border-accent focus:outline-none disabled:opacity-50"
              />
              <button
                type="button"
                tabIndex={-1}
                onClick={() => setShowPw((v) => !v)}
                aria-label={showPw ? "Masquer" : "Afficher"}
                className="absolute right-2.5 top-1/2 -translate-y-1/2 text-inkMuted hover:text-ink"
              >
                {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
              </button>
            </div>
          </div>

          {errorMsg && (
            <div className="flex items-center gap-2 rounded-md border border-statusErr/40 bg-statusErr/10 px-3 py-2 text-xs text-statusErr">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{errorMsg}</span>
            </div>
          )}

          <div className="flex items-center justify-between pt-1">
            <span className="inline-flex items-center gap-1.5 text-[11px] text-inkMuted">
              <ShieldCheck className="h-3.5 w-3.5 text-statusOk" />
              Hash PBKDF2-SHA256 · Anti force brute
            </span>
            <div className="flex items-center gap-2">
              <Button type="button" variant="ghost" size="md" onClick={onClose}>
                Annuler
              </Button>
              <Button
                type="submit"
                variant="primary"
                size="md"
                disabled={submitting || lockedSecs > 0 || password.length < 4}
              >
                {lockedSecs > 0 ? `Bloqué (${lockedSecs}s)` : submitting ? "Vérification..." : "Déverrouiller"}
              </Button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}
