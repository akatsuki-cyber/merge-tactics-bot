import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  X,
  Smartphone,
  Wifi,
  Monitor,
  Camera,
  Gamepad2,
  Crown,
  CheckCircle2,
  AlertCircle,
  RefreshCw,
  ShieldCheck,
  Battery,
  Keyboard,
} from "lucide-react";
import type { BotConfig, DeviceInfo, RulerId } from "../lib/types";
import { RULER_CATALOG } from "../lib/rulers";
import { WIKI_RULER_MAP } from "../lib/season12";
import { SPRING_SHEET } from "../lib/motion";
import { Button, Kbd, SegmentedControl, type SegmentOption } from "./ui/Primitives";

interface OnboardingModalProps {
  open: boolean;
  config: BotConfig;
  devices: DeviceInfo[];
  onClose: () => void;
  onRefreshDevices: () => Promise<void>;
  onSelectDevice: (serial: string | null) => Promise<void>;
  onWifiConnect: (address: string) => Promise<string>;
  onWifiPair: (address: string, code: string) => Promise<string>;
  onLaunchGame: () => Promise<string>;
  onCaptureFrame: () => Promise<string>;
  onSelectRuler: (ruler: RulerId) => Promise<void>;
  onFinishOnboarding: () => void;
}

type StepId = "devices" | "screen" | "strategy";

const STEP_OPTIONS: Array<SegmentOption<StepId>> = [
  { value: "devices", label: "1. Appareils & Wi-Fi" },
  { value: "screen", label: "2. Écran & Jeu" },
  { value: "strategy", label: "3. Ruler & Sécurité" },
];

export function OnboardingModal({
  open,
  config,
  devices,
  onClose,
  onRefreshDevices,
  onSelectDevice,
  onWifiConnect,
  onWifiPair,
  onLaunchGame,
  onCaptureFrame,
  onSelectRuler,
  onFinishOnboarding,
}: OnboardingModalProps) {
  const [step, setStep] = useState<StepId>("devices");
  const [wifiAddr, setWifiAddr] = useState("");
  const [pairAddr, setPairAddr] = useState("");
  const [pairCode, setPairCode] = useState("");
  const [showPair, setShowPair] = useState(false);
  const [busy, setBusy] = useState(false);
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string } | null>(null);
  const [previewImg, setPreviewImg] = useState<string | null>(null);

  useEffect(() => {
    if (!open) {
      setFeedback(null);
      return;
    }
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const readyDevices = devices.filter((d) => d.state === "device");
  const unauthDevices = devices.filter((d) => d.state === "unauthorized");

  const runAction = async (fn: () => Promise<string>) => {
    setBusy(true);
    setFeedback(null);
    try {
      const msg = await fn();
      setFeedback({ ok: true, msg });
      await onRefreshDevices();
    } catch (e) {
      setFeedback({ ok: false, msg: String(e instanceof Error ? e.message : e) });
    } finally {
      setBusy(false);
    }
  };

  const handleCapture = async () => {
    setBusy(true);
    setFeedback(null);
    try {
      const dataUrl = await onCaptureFrame();
      setPreviewImg(dataUrl);
      setFeedback({ ok: true, msg: "Capture reçue ! Vérifie que Clash Royale est bien visible." });
    } catch (e) {
      setFeedback({ ok: false, msg: String(e instanceof Error ? e.message : e) });
    } finally {
      setBusy(false);
    }
  };

  return (
    <AnimatePresence>
      {open && (
        <motion.div
          key="onboarding-scrim"
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          exit={{ opacity: 0 }}
          transition={{ duration: 0.2 }}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/65 p-4 backdrop-blur-md"
          role="dialog"
          aria-modal="true"
          aria-labelledby="onboarding-title"
          onClick={(e) => {
            if (e.target === e.currentTarget) onClose();
          }}
        >
          <motion.div
            key="onboarding-sheet"
            initial={{ opacity: 0, scale: 0.95, y: 10 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 8 }}
            transition={SPRING_SHEET}
            className="material-popover flex max-h-[88vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl"
          >
            {/* Header */}
            <div className="flex items-center justify-between gap-3 border-b border-white/[0.06] px-5 py-3.5">
              <div>
                <h2 id="onboarding-title" className="type-section text-ink">
                  Hub Appareils & Assistant de préparation
                </h2>
                <p className="type-caption text-inkMuted mt-0.5">
                  Configure USB, Émulateur PC (BlueStacks) ou Wi-Fi ADB sans terminal.
                </p>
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

            {/* Step Segmented Bar */}
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/[0.06] bg-canvas/45 px-5 py-2.5">
              <SegmentedControl
                options={STEP_OPTIONS}
                value={step}
                onChange={setStep}
                layoutId="onboarding-step-seg"
                tone="accent"
              />
              <Button variant="ghost" size="sm" disabled={busy} onClick={onRefreshDevices}>
                <RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin text-accent" : ""}`} />
                Scanner
              </Button>
            </div>

            {/* Body */}
            <div className="flex-1 overflow-y-auto p-5 space-y-4">
              {feedback && (
                <div
                  className={`flex items-center gap-2 rounded-inner border px-3 py-2 text-xs ${
                    feedback.ok
                      ? "border-statusOk/40 bg-statusOk/15 text-statusOk"
                      : "border-statusErr/40 bg-statusErr/15 text-statusErr"
                  }`}
                >
                  {feedback.ok ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0" />
                  ) : (
                    <AlertCircle className="h-4 w-4 shrink-0" />
                  )}
                  <span>{feedback.msg}</span>
                </div>
              )}

              {step === "devices" && (
                <div className="space-y-4">
                  {/* Detected Devices */}
                  <div className="space-y-2">
                    <div className="type-overline text-inkMuted">
                      Appareils détectés ({devices.length})
                    </div>
                    {devices.length === 0 ? (
                      <div className="rounded-inner border border-dashed border-white/15 bg-canvas/60 p-4 text-xs text-inkMuted">
                        Aucun appareil détecté. Branche un câble USB (avec Débogage USB activé),
                        lance BlueStacks / MuMu, ou connecte ta tablette en Wi-Fi ci-dessous.
                      </div>
                    ) : (
                      <div className="space-y-1.5">
                        {devices.map((d) => {
                          const isReady = d.state === "device";
                          const isSelected =
                            isReady &&
                            (config.adb_serial === d.serial ||
                              (!config.adb_serial && readyDevices[0]?.serial === d.serial));
                          return (
                            <div
                              key={d.serial}
                              className={`flex flex-wrap items-center justify-between gap-2 rounded-inner border px-3.5 py-2.5 text-xs ${
                                isSelected
                                  ? "border-accent/50 bg-accent/10"
                                  : "border-white/10 bg-canvas/70"
                              }`}
                            >
                              <div className="flex items-center gap-2.5 min-w-0">
                                {d.is_emulator ? (
                                  <Monitor className="h-4 w-4 text-accent shrink-0" />
                                ) : (
                                  <Smartphone className="h-4 w-4 text-accent shrink-0" />
                                )}
                                <div className="min-w-0">
                                  <div className="font-semibold text-ink truncate">{d.model}</div>
                                  <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] text-inkMuted">
                                    <span>{d.serial}</span>
                                    {d.battery_pct !== null && (
                                      <span className="inline-flex items-center gap-0.5 text-statusOk">
                                        <Battery className="h-3 w-3" />
                                        {d.battery_pct}%
                                      </span>
                                    )}
                                    {d.temp_c !== null && <span>{Math.round(d.temp_c)}°C</span>}
                                  </div>
                                </div>
                              </div>
                              <div>
                                {isReady ? (
                                  <Button
                                    variant={isSelected ? "primary" : "secondary"}
                                    size="sm"
                                    onClick={() => onSelectDevice(d.serial)}
                                  >
                                    {isSelected ? "Actif ✓" : "Utiliser"}
                                  </Button>
                                ) : (
                                  <span className="rounded-md border border-statusWarn/40 bg-statusWarn/15 px-2 py-1 text-[11px] font-medium text-statusWarn">
                                    {d.state === "unauthorized"
                                      ? "Autoriser sur l'écran Android"
                                      : d.state}
                                  </span>
                                )}
                              </div>
                            </div>
                          );
                        })}
                      </div>
                    )}
                    {unauthDevices.length > 0 && (
                      <p className="type-caption text-statusWarn">
                        Astuce : déverrouille ta tablette, coche « Toujours autoriser depuis cet
                        ordinateur » puis appuie sur Autoriser.
                      </p>
                    )}
                  </div>

                  {/* Wi-Fi ADB Connect & Pair */}
                  <div className="rounded-xl border border-white/10 bg-canvas/65 p-4 space-y-3">
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <Wifi className="h-4 w-4 text-accent" />
                        <span className="text-xs font-semibold text-ink">
                          Connexion Wi-Fi ADB (sans câble)
                        </span>
                      </div>
                      <button
                        type="button"
                        onClick={() => setShowPair((v) => !v)}
                        className="text-[11px] font-medium text-accent hover:underline"
                      >
                        {showPair ? "Masquer couplage Android 11+" : "Premier couplage (code 6 chiffres)"}
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <input
                        type="text"
                        value={wifiAddr}
                        onChange={(e) => setWifiAddr(e.target.value)}
                        placeholder="192.168.1.42:5555 (ou port Débogage sans fil)"
                        className="h-8 flex-1 min-w-[200px] rounded-[8px] border border-white/15 bg-surface px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                      />
                      <Button
                        variant="secondary"
                        size="sm"
                        disabled={busy || !wifiAddr.trim()}
                        onClick={() => runAction(() => onWifiConnect(wifiAddr))}
                      >
                        Connecter
                      </Button>
                    </div>

                    {showPair && (
                      <div className="grid grid-cols-1 sm:grid-cols-12 gap-2 border-t border-white/[0.06] pt-3">
                        <input
                          type="text"
                          value={pairAddr}
                          onChange={(e) => setPairAddr(e.target.value)}
                          placeholder="IP:Port couplage (ex. 192.168.1.42:37123)"
                          className="h-8 sm:col-span-6 rounded-[8px] border border-white/15 bg-surface px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                        />
                        <input
                          type="text"
                          inputMode="numeric"
                          maxLength={6}
                          value={pairCode}
                          onChange={(e) => setPairCode(e.target.value.replace(/[^0-9]/g, ""))}
                          placeholder="Code 6 chiffres"
                          className="h-8 sm:col-span-3 rounded-[8px] border border-white/15 bg-surface px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                        />
                        <Button
                          variant="primary"
                          size="sm"
                          className="sm:col-span-3 h-8"
                          disabled={busy || !pairAddr.trim() || pairCode.length !== 6}
                          onClick={() => runAction(() => onWifiPair(pairAddr, pairCode))}
                        >
                          Associer
                        </Button>
                      </div>
                    )}
                  </div>
                </div>
              )}

              {step === "screen" && (
                <div className="grid grid-cols-1 sm:grid-cols-12 gap-4 items-start">
                  <div className="sm:col-span-7 space-y-3">
                    <div className="space-y-1">
                      <h3 className="type-section text-ink">Test en direct de ton écran</h3>
                      <p className="type-caption text-inkMuted">
                        Lance Clash Royale en 1 clic puis capture un aperçu pour confirmer que le
                        bot voit bien l'accueil Merge Tactics (bouton <strong>Batalla</strong>).
                      </p>
                    </div>

                    <div className="flex flex-wrap gap-2">
                      <Button
                        variant="secondary"
                        size="md"
                        disabled={busy || readyDevices.length === 0}
                        onClick={() => runAction(onLaunchGame)}
                      >
                        <Gamepad2 className="h-4 w-4 text-accent" />
                        Ouvrir Clash Royale
                      </Button>
                      <Button
                        variant="primary"
                        size="md"
                        disabled={busy || readyDevices.length === 0}
                        onClick={handleCapture}
                      >
                        <Camera className="h-4 w-4" />
                        Capturer l'écran live
                      </Button>
                    </div>

                    <div className="rounded-inner border border-white/10 bg-canvas/65 p-3 space-y-1.5 text-xs text-inkMuted">
                      <div className="font-semibold text-ink">Rappel rapide :</div>
                      <div>• Jeu en <strong>espagnol</strong> (bouton <strong>Batalla</strong> visible)</div>
                      <div>• Tablette déverrouillée en mode portrait</div>
                      <div>• Résolution 900×1600 appliquée & restaurée automatiquement</div>
                    </div>
                  </div>

                  <div className="sm:col-span-5 flex justify-center">
                    <div className="flex h-64 w-36 items-center justify-center overflow-hidden rounded-2xl border-2 border-white/15 bg-canvas">
                      {previewImg ? (
                        <img
                          src={previewImg}
                          alt="Aperçu écran Android"
                          className="h-full w-full object-contain"
                        />
                      ) : (
                        <div className="px-3 text-center type-caption text-inkMuted">
                          Clique sur « Capturer l'écran live » pour vérifier le rendu
                        </div>
                      )}
                    </div>
                  </div>
                </div>
              )}

              {step === "strategy" && (
                <div className="space-y-4">
                  <div className="space-y-2">
                    <div className="flex items-center gap-2 type-overline text-inkMuted">
                      <Crown className="h-3.5 w-3.5 text-gold" />
                      Choisis ton Ruler ({RULER_CATALOG.length} profils disponibles)
                    </div>
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                      {RULER_CATALOG.map((r) => {
                        const sel = config.ruler === r.id;
                        const rImg = WIKI_RULER_MAP[r.id]?.image;
                        return (
                          <button
                            key={r.id}
                            type="button"
                            onClick={() => onSelectRuler(r.id)}
                            className={`press-tactile flex items-start gap-2.5 rounded-inner border p-2.5 text-left ${
                              sel
                                ? "border-accent/55 bg-accent/10"
                                : "border-white/10 bg-canvas/65 hover:bg-white/5"
                            }`}
                          >
                            <div className="flex h-10 w-10 shrink-0 items-center justify-center overflow-hidden rounded-lg border border-white/15 bg-surface">
                              {rImg ? (
                                <img
                                  src={rImg}
                                  alt=""
                                  decoding="sync"
                                  className="h-full w-full object-cover"
                                />
                              ) : (
                                <Crown className="h-4 w-4 text-gold" />
                              )}
                            </div>
                            <div className="min-w-0 flex-1">
                              <div className="flex items-center justify-between gap-2">
                                <span className="text-xs font-semibold text-ink truncate">
                                  {r.name}
                                </span>
                                <span
                                  className={`shrink-0 rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                    r.maturity === "calibrated"
                                      ? "bg-statusOk/15 text-statusOk"
                                      : r.maturity === "beta"
                                      ? "bg-accent/15 text-accent"
                                      : "bg-white/10 text-inkMuted"
                                  }`}
                                >
                                  {r.badge}
                                </span>
                              </div>
                              <p className="type-caption text-inkMuted mt-0.5">{r.summary}</p>
                            </div>
                          </button>
                        );
                      })}
                    </div>
                  </div>

                  <div className="rounded-inner border border-white/10 bg-canvas/65 p-3.5 space-y-2 text-xs">
                    <div className="flex items-center gap-2 font-semibold text-ink">
                      <Keyboard className="h-4 w-4 text-accent" />
                      Raccourcis d'urgence globaux (actifs partout dans Windows)
                    </div>
                    <div className="flex flex-wrap items-center gap-4 text-inkMuted">
                      <span className="inline-flex items-center gap-1.5">
                        <Kbd>Ctrl+Alt+P</Kbd> Pause / Reprendre
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <Kbd>Ctrl+Alt+X</Kbd> Arrêt d'urgence + restauration écran
                      </span>
                    </div>
                    <div className="flex items-center gap-1.5 type-caption text-statusOk pt-0.5">
                      <ShieldCheck className="h-3.5 w-3.5 shrink-0" />
                      Fermer la fenêtre pendant un match réduit l'app dans la barre système sans couper la partie.
                    </div>
                  </div>
                </div>
              )}
            </div>

            {/* Footer */}
            <div className="flex items-center justify-between border-t border-white/[0.06] bg-canvas/55 px-5 py-3">
              <span className="type-caption text-inkMuted">
                {readyDevices.length > 0
                  ? `${readyDevices.length} appareil(s) prêt(s)`
                  : "Tu peux modifier ces réglages à tout moment"}
              </span>
              <div className="flex items-center gap-2">
                {step === "devices" && (
                  <Button variant="primary" size="sm" onClick={() => setStep("screen")}>
                    Suivant : Écran & Jeu →
                  </Button>
                )}
                {step === "screen" && (
                  <Button variant="primary" size="sm" onClick={() => setStep("strategy")}>
                    Suivant : Ruler & Sécurité →
                  </Button>
                )}
                {step === "strategy" && (
                  <Button variant="primary" size="sm" onClick={onFinishOnboarding}>
                    Terminer & jouer ✓
                  </Button>
                )}
              </div>
            </div>
          </motion.div>
        </motion.div>
      )}
    </AnimatePresence>
  );
}
