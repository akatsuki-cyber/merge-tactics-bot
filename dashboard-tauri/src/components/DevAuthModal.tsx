import { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import { Lock, Eye, EyeOff, ShieldCheck, AlertCircle, X } from "lucide-react";
import { Button, Kbd } from "./ui/Primitives";
import { SPRING_SHEET } from "../lib/motion";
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
  const [shakeCount, setShakeCount] = useState(0);
  const inputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!open) {
      setPassword("");
      setShowPw(false);
      setErrorMsg(null);
      return;
    }
    // Focus on next paint frame — zero artificial delay (§1 Kill Latency)
    const raf = window.requestAnimationFrame(() => inputRef.current?.focus());
    return () => window.cancelAnimationFrame(raf);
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
        setShakeCount((k) => k + 1);
        if (res.locked_secs > 0) setLockedSecs(res.locked_secs);
        window.requestAnimationFrame(() => inputRef.current?.focus());
      }
    } catch {
      setErrorMsg("Erreur interne de vérification.");
      setShakeCount((k) => k + 1);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          key="dev-auth-scrim"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-md"
          role="dialog"
          aria-modal="true"
          aria-labelledby="dev-auth-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          {/* Symmetric materialization: enters & exits along the exact same spatial path */}
          <motion.div
            key="dev-auth-sheet"
            initial={{ opacity: 0, scale: 0.94, y: 8 }}
            animate={{
              opacity: 1,
              scale: 1,
              y: 0,
              x: shakeCount > 0 ? [0, -7, 7, -4, 4, 0] : 0,
            }}
            exit={{ opacity: 0, scale: 0.95, y: 6 }}
            transition={
              shakeCount > 0
                ? { x: { duration: 0.32 }, default: SPRING_SHEET }
                : SPRING_SHEET
            }
            onAnimationComplete={() => {
              if (shakeCount > 0) setShakeCount(0);
            }}
            className="material-popover w-full max-w-[436px] overflow-hidden rounded-2xl"
          >
            <div className="p-5">
              <div className="flex items-start justify-between gap-3">
                <div className="flex items-center gap-3">
                  <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-inner border border-accent/35 bg-accent/15 text-accent">
                    <Lock className="h-4 w-4" />
                  </div>
                  <div>
                    <h2 id="dev-auth-title" className="type-section text-ink">
                      Accès Mode Développeur
                    </h2>
                    <p className="type-caption text-inkMuted mt-0.5">
                      Déverrouille la console live, les stats, le suivi des bugs et les réglages.
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={onClose}
                  aria-label="Fermer"
                  className="press-tactile rounded-lg p-1.5 text-inkMuted hover:bg-white/10 hover:text-ink"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>

              <form onSubmit={handleSubmit} className="mt-4 space-y-3.5" autoComplete="off">
                <div>
                  <label
                    htmlFor="dev-pw-input"
                    className="mb-1.5 block text-xs font-medium text-inkMuted"
                  >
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
                      placeholder="Saisis ton mot de passe..."
                      className="h-10 w-full rounded-inner border border-white/15 bg-canvas/90 pl-3.5 pr-10 font-mono text-sm text-ink placeholder:text-inkMuted/50 focus:border-accent focus:outline-none focus:ring-2 focus:ring-accent/25 disabled:opacity-50 transition-colors"
                    />
                    <button
                      type="button"
                      tabIndex={-1}
                      onClick={() => setShowPw((v) => !v)}
                      aria-label={showPw ? "Masquer" : "Afficher"}
                      className="press-tactile absolute right-2 top-1/2 -translate-y-1/2 rounded-md p-1.5 text-inkMuted hover:text-ink"
                    >
                      {showPw ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                    </button>
                  </div>
                </div>

                <AnimatePresence initial={false}>
                  {errorMsg && (
                    <motion.div
                      key="auth-error"
                      initial={{ opacity: 0, height: 0 }}
                      animate={{ opacity: 1, height: "auto" }}
                      exit={{ opacity: 0, height: 0 }}
                      transition={SPRING_SHEET}
                      className="overflow-hidden"
                    >
                      <div className="flex items-center gap-2 rounded-inner border border-statusErr/40 bg-statusErr/15 px-3 py-2 text-xs text-statusErr">
                        <AlertCircle className="h-4 w-4 shrink-0" />
                        <span>{errorMsg}</span>
                      </div>
                    </motion.div>
                  )}
                </AnimatePresence>

                <div className="flex items-center justify-end gap-2 pt-1">
                  <Button type="button" variant="ghost" size="md" onClick={onClose}>
                    Annuler
                  </Button>
                  <Button
                    type="submit"
                    variant="primary"
                    size="md"
                    loading={submitting}
                    disabled={lockedSecs > 0 || password.length < 4}
                  >
                    {lockedSecs > 0
                      ? `Bloqué (${lockedSecs}s)`
                      : submitting
                      ? "Vérification..."
                      : "Déverrouiller"}
                  </Button>
                </div>
              </form>
            </div>

            <div className="flex items-center justify-between border-t border-white/[0.06] bg-canvas/55 px-5 py-2.5 type-caption text-inkMuted">
              <span className="inline-flex items-center gap-1.5">
                <ShieldCheck className="h-3.5 w-3.5 text-statusOk shrink-0" />
                PBKDF2-SHA256 · Protection anti force brute
              </span>
              <Kbd>Échap</Kbd>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
