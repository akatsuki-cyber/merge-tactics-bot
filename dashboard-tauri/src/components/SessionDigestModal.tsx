import { useEffect, useMemo } from "react";
import { AnimatePresence, motion } from "motion/react";
import { X, Download, Trophy, CheckCircle2, Play } from "lucide-react";
import {
  downloadDataUrlPng,
  renderVictoryCardDataUrl,
  type VictoryCardInput,
} from "../lib/victoryCard";
import { SPRING_SHEET } from "../lib/motion";
import { Button } from "./ui/Primitives";

export interface SessionDigestSummary {
  title: string;
  subtitle: string;
  matchesPlayed: number;
  top2Count: number;
  trophiesDelta: number;
  screenRestored: boolean;
  card: VictoryCardInput;
}

interface SessionDigestModalProps {
  digest: SessionDigestSummary | null;
  onClose: () => void;
  onRelaunch?: () => void;
}

export function SessionDigestModal({
  digest,
  onClose,
  onRelaunch,
}: SessionDigestModalProps) {
  useEffect(() => {
    if (!digest) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [digest, onClose]);

  const cardPng = useMemo(
    () => (digest ? renderVictoryCardDataUrl(digest.card) : ""),
    [digest]
  );

  return (
    <AnimatePresence>
      {digest && (
        <motion.div
          key="digest-scrim"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-md"
          role="dialog"
          aria-modal="true"
          onClick={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <motion.div
            key="digest-sheet"
            initial={{ opacity: 0, scale: 0.95, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 8 }}
            transition={SPRING_SHEET}
            className="material-popover w-full max-w-2xl overflow-hidden rounded-2xl"
          >
            <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-3.5">
              <div className="flex items-center gap-2.5">
                <Trophy className="h-4 w-4 text-gold" />
                <div>
                  <h2 className="type-section text-ink">{digest.title}</h2>
                  <p className="type-caption text-inkMuted">{digest.subtitle}</p>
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

            <div className="p-5 space-y-4">
              {digest.matchesPlayed > 0 && (
                <div className="grid grid-cols-3 gap-2.5 text-center">
                  <div className="rounded-inner border border-white/10 bg-canvas/70 p-2.5">
                    <div className="text-[10px] text-inkMuted">Parties</div>
                    <div className="text-lg font-bold font-mono text-ink">
                      {digest.matchesPlayed}
                    </div>
                  </div>
                  <div className="rounded-inner border border-white/10 bg-canvas/70 p-2.5">
                    <div className="text-[10px] text-inkMuted">Top 2</div>
                    <div className="text-lg font-bold font-mono text-accent">
                      {digest.top2Count}/{digest.matchesPlayed}
                    </div>
                  </div>
                  <div className="rounded-inner border border-white/10 bg-canvas/70 p-2.5">
                    <div className="text-[10px] text-inkMuted">Trophées nets</div>
                    <div
                      className={`text-lg font-bold font-mono ${
                        digest.trophiesDelta >= 0 ? "text-statusOk" : "text-statusErr"
                      }`}
                    >
                      {digest.trophiesDelta >= 0 ? "+" : ""}
                      {digest.trophiesDelta}
                    </div>
                  </div>
                </div>
              )}

              {/* Generated HD 1200x630 PNG Victory Card Preview */}
              {cardPng && (
                <div className="overflow-hidden rounded-xl border border-white/15 bg-canvas">
                  <img
                    src={cardPng}
                    alt="Aperçu carte victoire HD"
                    className="w-full h-auto block"
                  />
                </div>
              )}

              {digest.screenRestored && (
                <div className="flex items-center gap-2 text-xs text-statusOk">
                  <CheckCircle2 className="h-4 w-4 shrink-0" />
                  <span>Résolution et mise en veille de l'appareil restaurées automatiquement.</span>
                </div>
              )}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/[0.06] bg-canvas/55 px-5 py-3">
              <Button
                variant="secondary"
                size="sm"
                disabled={!cardPng}
                onClick={() =>
                  downloadDataUrlPng(
                    cardPng,
                    `merge-tactics-card-${Date.now()}.png`
                  )
                }
              >
                <Download className="h-3.5 w-3.5 text-gold" />
                Télécharger Carte PNG HD (1200×630)
              </Button>
              <div className="flex items-center gap-2">
                {onRelaunch && (
                  <Button
                    variant="primary"
                    size="sm"
                    onClick={() => {
                      onClose();
                      onRelaunch();
                    }}
                  >
                    <Play className="h-3.5 w-3.5 fill-current" />
                    Relancer une session
                  </Button>
                )}
                <Button variant="ghost" size="sm" onClick={onClose}>
                  Fermer
                </Button>
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
