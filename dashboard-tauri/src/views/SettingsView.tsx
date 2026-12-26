import { useCallback, useEffect, useMemo, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import {
  Save,
  RotateCcw,
  CheckCircle2,
  AlertCircle,
  ShieldCheck,
  KeyRound,
  Copy,
  Eye,
  EyeOff,
  Braces,
  SlidersHorizontal,
  Code2,
  FolderOpen,
} from "lucide-react";
import type { AppLanguage, BotConfig, DevAuthStatus, DeviceInfo, RulerId, ThemeMode } from "../lib/types";
import { DEFAULT_CONFIG } from "../lib/tauri";
import { RULER_CATALOG } from "../lib/rulers";
import { isSoundEnabled, playCue, setSoundEnabled } from "../lib/sound";
import { SPRING_SHEET } from "../lib/motion";
import {
  Button,
  Card,
  InsetGroup,
  Kbd,
  SegmentedControl,
  SwitchRow,
  type SegmentOption,
} from "../components/ui/Primitives";
import type { ToastNotice } from "../components/ToastBar";

interface SettingsViewProps {
  config: BotConfig;
  devices: DeviceInfo[];
  authStatus: DevAuthStatus | null;
  onPickFolder: (currentPath?: string) => Promise<string | null>;
  onSave: (cfg: BotConfig) => Promise<string>;
  onChangePassword: (currentPw: string, newPw: string) => Promise<string>;
  onNotify: (kind: ToastNotice["kind"], text: string) => void;
}

type SettingsMode = "visual" | "json";

const MODE_OPTIONS: Array<SegmentOption<SettingsMode>> = [
  {
    value: "visual",
    label: (
      <span className="inline-flex items-center gap-1.5">
        <SlidersHorizontal className="h-3.5 w-3.5" />
        Réglages
      </span>
    ),
  },
  {
    value: "json",
    label: (
      <span className="inline-flex items-center gap-1.5">
        <Code2 className="h-3.5 w-3.5" />
        JSON brut
      </span>
    ),
  },
];

export function SettingsView({
  config,
  devices,
  authStatus,
  onPickFolder,
  onSave,
  onChangePassword,
  onNotify,
}: SettingsViewProps) {
  const [mode, setMode] = useState<SettingsMode>("visual");
  const [draft, setDraft] = useState<BotConfig>(config);
  const [jsonText, setJsonText] = useState(() => JSON.stringify(config, null, 2));
  const [jsonErr, setJsonErr] = useState<string | null>(null);
  const [saving, setSaving] = useState(false);
  const [soundOn, setSoundOn] = useState(() => isSoundEnabled());

  const [curPw, setCurPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [confirmPw, setConfirmPw] = useState("");
  const [showPw, setShowPw] = useState(false);
  const [pwFeedback, setPwFeedback] = useState<{ ok: boolean; msg: string } | null>(null);
  const [pwBusy, setPwBusy] = useState(false);

  useEffect(() => {
    setDraft(config);
    setJsonText(JSON.stringify(config, null, 2));
    setJsonErr(null);
  }, [config]);

  const isDirty = useMemo(() => {
    return (
      draft.bot_root !== config.bot_root ||
      draft.planner !== config.planner ||
      draft.transport !== config.transport ||
      draft.ruler !== config.ruler ||
      draft.default_matches !== config.default_matches ||
      draft.record_flight !== config.record_flight ||
      draft.auto_search !== config.auto_search ||
      draft.collect_dataset !== config.collect_dataset ||
      draft.start_minimized !== config.start_minimized ||
      draft.notify_on_error !== config.notify_on_error ||
      draft.high_contrast !== config.high_contrast ||
      (draft.adb_serial || null) !== (config.adb_serial || null) ||
      draft.theme !== config.theme ||
      draft.language !== config.language ||
      draft.overnight_mode !== config.overnight_mode ||
      draft.min_battery !== config.min_battery ||
      draft.max_hours !== config.max_hours ||
      draft.max_temp_c !== config.max_temp_c ||
      draft.minimize_to_tray !== config.minimize_to_tray
    );
  }, [draft, config]);

  const updateField = <K extends keyof BotConfig>(key: K, val: BotConfig[K]) => {
    const next = { ...draft, [key]: val };
    setDraft(next);
    setJsonText(JSON.stringify(next, null, 2));
    setJsonErr(null);
  };

  const handleToggleSound = (enabled: boolean) => {
    setSoundEnabled(enabled);
    setSoundOn(enabled);
    if (enabled) playCue("commit");
  };

  const handleJsonChange = (raw: string) => {
    setJsonText(raw);
    try {
      const parsed = JSON.parse(raw) as Partial<BotConfig>;
      if (!parsed || typeof parsed !== "object") {
        setJsonErr("Le JSON doit être un objet.");
        return;
      }
      if (parsed.planner && !["expectimax", "search", "greedy"].includes(parsed.planner)) {
        setJsonErr("planner doit être expectimax, search ou greedy.");
        return;
      }
      if (parsed.transport && !["auto", "scrcpy", "adb"].includes(parsed.transport)) {
        setJsonErr("transport doit être auto, scrcpy ou adb.");
        return;
      }
      if (
        parsed.default_matches !== undefined &&
        (typeof parsed.default_matches !== "number" ||
          !Number.isInteger(parsed.default_matches) ||
          parsed.default_matches < 0 ||
          parsed.default_matches > 999)
      ) {
        setJsonErr("default_matches doit être un entier entre 0 et 999.");
        return;
      }
      setDraft({ ...draft, ...parsed });
      setJsonErr(null);
    } catch (e) {
      setJsonErr(`Syntaxe JSON invalide : ${(e as Error).message}`);
    }
  };

  const handleSave = useCallback(async () => {
    if (jsonErr || saving) return;
    setSaving(true);
    try {
      const path = await onSave(draft);
      playCue("commit");
      onNotify("ok", `Configuration enregistrée (${path})`);
    } catch (e) {
      onNotify("error", String(e));
    } finally {
      setSaving(false);
    }
  }, [draft, jsonErr, onNotify, onSave, saving]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (!jsonErr && isDirty) {
          handleSave();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [handleSave, isDirty, jsonErr]);

  const handleDiscard = () => {
    setDraft(config);
    setJsonText(JSON.stringify(config, null, 2));
    setJsonErr(null);
  };

  const handleReset = () => {
    setDraft(DEFAULT_CONFIG);
    setJsonText(JSON.stringify(DEFAULT_CONFIG, null, 2));
    setJsonErr(null);
    onNotify("info", "Valeurs par défaut chargées — clique sur Sauvegarder pour appliquer.");
  };

  const handleFormatJson = () => {
    if (jsonErr) return;
    setJsonText(JSON.stringify(draft, null, 2));
  };

  const handleCopyJson = async () => {
    try {
      await navigator.clipboard.writeText(jsonText);
      onNotify("ok", "JSON copié dans le presse-papiers.");
    } catch {
      onNotify("error", "Copie impossible.");
    }
  };

  const handlePasswordSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newPw.length < 4 || newPw.length > 64) {
      setPwFeedback({
        ok: false,
        msg: "Le nouveau mot de passe doit contenir entre 4 et 64 caractères.",
      });
      return;
    }
    if (newPw !== confirmPw) {
      setPwFeedback({ ok: false, msg: "La confirmation ne correspond pas." });
      return;
    }
    setPwBusy(true);
    setPwFeedback(null);
    try {
      const msg = await onChangePassword(curPw, newPw);
      setCurPw("");
      setNewPw("");
      setConfirmPw("");
      playCue("commit");
      setPwFeedback({ ok: true, msg });
    } catch (err) {
      setPwFeedback({ ok: false, msg: String(err instanceof Error ? err.message : err) });
    } finally {
      setPwBusy(false);
    }
  };

  const pwLenOk = newPw.length >= 4 && newPw.length <= 64;
  const pwMatchOk = newPw.length > 0 && newPw === confirmPw;

  return (
    <div className="mx-auto max-w-3xl space-y-5 pb-16">
      {/* Top Mode Switcher (macOS System Settings calm header) */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="type-title text-ink">Paramètres</h1>
          <p className="type-caption text-inkMuted mt-0.5">
            Stockés localement dans <span className="font-mono">config/dashboard_config.json</span>
          </p>
        </div>

        <div className="flex items-center gap-2">
          <SegmentedControl
            options={MODE_OPTIONS}
            value={mode}
            onChange={setMode}
            layoutId="settings-mode-seg"
            tone="accent"
          />
          <Button variant="ghost" size="sm" onClick={handleReset} title="Charger les valeurs par défaut">
            <RotateCcw className="h-3.5 w-3.5" />
            Défaut
          </Button>
        </div>
      </div>

      {mode === "visual" ? (
        <div className="space-y-5">
          {/* Section 1: Engine & AI Strategy */}
          <section className="space-y-2">
            <h2 className="type-overline px-1 text-inkMuted">Moteur & Stratégie IA</h2>
            <InsetGroup>
              <div className="px-4 py-3 space-y-1.5">
                <label className="block text-xs font-medium text-ink">
                  Dossier racine du bot
                </label>
                <p className="type-caption text-inkMuted">
                  Répertoire contenant <span className="font-mono">run_tablet.py</span> et les modèles IA (stocké dans <span className="font-mono">%APPDATA%</span>).
                </p>
                <div className="mt-1 flex items-center gap-2">
                  <input
                    type="text"
                    value={draft.bot_root}
                    onChange={(e) => updateField("bot_root", e.target.value)}
                    className="h-9 flex-1 rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                  />
                  <Button
                    type="button"
                    variant="secondary"
                    size="md"
                    onClick={async () => {
                      const picked = await onPickFolder(draft.bot_root);
                      if (picked) updateField("bot_root", picked);
                    }}
                  >
                    <FolderOpen className="h-4 w-4" />
                    Parcourir…
                  </Button>
                </div>
              </div>

              <div className="px-4 py-3 space-y-1.5">
                <label className="block text-xs font-medium text-ink">
                  Appareil Android cible (ADB)
                </label>
                <p className="type-caption text-inkMuted">
                  En mode Auto, le premier appareil prêt est utilisé. Sélectionne un appareil précis si plusieurs sont branchés (ex. Tablette + BlueStacks).
                </p>
                <select
                  value={draft.adb_serial ?? ""}
                  onChange={(e) => updateField("adb_serial", e.target.value || null)}
                  className="mt-1 h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                >
                  <option value="">Automatique (premier appareil prêt)</option>
                  {devices
                    .filter((d) => d.state === "device")
                    .map((d) => (
                      <option key={d.serial} value={d.serial}>
                        {d.model} · {d.serial}
                        {d.battery_pct !== null ? ` (${d.battery_pct}%)` : ""}
                      </option>
                    ))}
                  {draft.adb_serial &&
                    !devices.some((d) => d.serial === draft.adb_serial && d.state === "device") && (
                      <option value={draft.adb_serial}>
                        {draft.adb_serial} (hors ligne)
                      </option>
                    )}
                </select>
              </div>

              <div className="grid grid-cols-1 gap-3 px-4 py-3 sm:grid-cols-2 lg:grid-cols-4">
                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">Ruler (6 profils)</label>
                  <select
                    value={draft.ruler}
                    onChange={(e) => updateField("ruler", e.target.value as RulerId)}
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                  >
                    {RULER_CATALOG.map((r) => (
                      <option key={r.id} value={r.id}>
                        {r.name} ({r.badge})
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">Planner IA</label>
                  <select
                    value={draft.planner}
                    onChange={(e) => updateField("planner", e.target.value as BotConfig["planner"])}
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                  >
                    <option value="expectimax">expectimax (recommandé)</option>
                    <option value="search">search (pool + 3★)</option>
                    <option value="greedy">greedy (rapide)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">Transport</label>
                  <select
                    value={draft.transport}
                    onChange={(e) =>
                      updateField("transport", e.target.value as BotConfig["transport"])
                    }
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                  >
                    <option value="auto">auto (scrcpy → adb)</option>
                    <option value="scrcpy">scrcpy (H.264)</option>
                    <option value="adb">adb (fallback)</option>
                  </select>
                </div>

                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">
                    Matchs par défaut (0 = ∞)
                  </label>
                  <input
                    type="number"
                    min={0}
                    max={999}
                    value={draft.default_matches}
                    onChange={(e) =>
                      updateField(
                        "default_matches",
                        Math.max(0, Math.min(999, Math.trunc(Number(e.target.value) || 0)))
                      )
                    }
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none tabular-nums"
                  />
                </div>
              </div>
            </InsetGroup>
          </section>

          {/* Section 1b: Overnight Safety Guards */}
          <section className="space-y-2">
            <h2 className="type-overline px-1 text-inkMuted">Mode Nuit & Protection Matérielle</h2>
            <InsetGroup>
              <SwitchRow
                checked={draft.overnight_mode}
                onChange={(v) => updateField("overnight_mode", v)}
                label="Activer le Mode Nuit (auto-reprise)"
                description="Supervise la batterie, la température et relance automatiquement le jeu en cas de coupure"
              />
              <div className="grid grid-cols-1 gap-3 px-4 py-3 sm:grid-cols-3">
                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">
                    Batterie min. (5–80%)
                  </label>
                  <input
                    type="number"
                    min={5}
                    max={80}
                    value={draft.min_battery}
                    onChange={(e) =>
                      updateField("min_battery", Math.max(5, Math.min(80, Number(e.target.value) || 15)))
                    }
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none tabular-nums"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">
                    Température max. (35–55°C)
                  </label>
                  <input
                    type="number"
                    min={35}
                    max={55}
                    value={draft.max_temp_c}
                    onChange={(e) =>
                      updateField("max_temp_c", Math.max(35, Math.min(55, Number(e.target.value) || 43)))
                    }
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none tabular-nums"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">
                    Durée max. (0.5–24h)
                  </label>
                  <input
                    type="number"
                    step={0.5}
                    min={0.5}
                    max={24}
                    value={draft.max_hours}
                    onChange={(e) =>
                      updateField("max_hours", Math.max(0.5, Math.min(24, Number(e.target.value) || 6)))
                    }
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none tabular-nums"
                  />
                </div>
              </div>
            </InsetGroup>
          </section>

          {/* Section 2: Capture & Vision */}
          <section className="space-y-2">
            <h2 className="type-overline px-1 text-inkMuted">Capture & Enregistrement</h2>
            <InsetGroup>
              <SwitchRow
                checked={draft.record_flight}
                onChange={(v) => updateField("record_flight", v)}
                label="FlightRecorder (boîte noire visuelle)"
                description="Enregistre les keyframes JPEG annotées et events.jsonl"
              />
              <SwitchRow
                checked={draft.auto_search}
                onChange={(v) => updateField("auto_search", v)}
                label="Auto-recherche « Batalla »"
                description="Enchaîne automatiquement les parties depuis le lobby"
              />
              <SwitchRow
                checked={draft.collect_dataset}
                onChange={(v) => updateField("collect_dataset", v)}
                label="Collecter dataset ONNX"
                description="Enregistre les crops SIFT vérifiés dans dataset/"
              />
            </InsetGroup>
          </section>

          {/* Section 3: App Preferences & Accessibility */}
          <section className="space-y-2">
            <h2 className="type-overline px-1 text-inkMuted">Préférences & Accessibilité</h2>
            <InsetGroup>
              <div className="grid grid-cols-1 gap-3 px-4 py-3 sm:grid-cols-2">
                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">Apparence</label>
                  <select
                    value={draft.theme}
                    onChange={(e) => updateField("theme", e.target.value as ThemeMode)}
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                  >
                    <option value="dark">Sombre (macOS Dark)</option>
                    <option value="light">Clair (macOS Light)</option>
                    <option value="system">Automatique (Système Windows)</option>
                  </select>
                </div>
                <div>
                  <label className="block text-xs font-medium text-inkMuted mb-1">
                    Langue de l'interface
                  </label>
                  <select
                    value={draft.language}
                    onChange={(e) => updateField("language", e.target.value as AppLanguage)}
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-2.5 text-xs text-ink focus:border-accent focus:outline-none"
                  >
                    <option value="fr">Français (FR)</option>
                    <option value="en">English (EN)</option>
                    <option value="es">Español (ES)</option>
                  </select>
                </div>
              </div>
              <SwitchRow
                checked={draft.minimize_to_tray}
                onChange={(v) => updateField("minimize_to_tray", v)}
                label="Réduire dans la barre système (Tray) si une partie tourne"
                description="Protège les matchs en cours : fermer la fenêtre masque l'app au lieu de couper le bot"
              />
              <SwitchRow
                checked={draft.notify_on_error}
                onChange={(v) => updateField("notify_on_error", v)}
                label="Notifications Windows sur erreur / crash"
                description="Alerte native si le bot plante ou perd la connexion USB"
              />
              <SwitchRow
                checked={soundOn}
                onChange={handleToggleSound}
                label="Retour sonore subtil (Web Audio local)"
                description="Signal discret sur fin de session propre ou erreur critique (100 % local)"
              />
              <SwitchRow
                checked={draft.start_minimized}
                onChange={(v) => updateField("start_minimized", v)}
                label="Lancer réduit"
                description="Démarre l'application en fenêtre réduite dans la barre des tâches"
              />
              <SwitchRow
                checked={draft.high_contrast}
                onChange={(v) => updateField("high_contrast", v)}
                label="Mode contraste renforcé"
                description="Bordures, textes secondaires et contours focus plus nets"
              />
            </InsetGroup>
          </section>

          {/* Section 4: Developer Mode Security */}
          <section className="space-y-2">
            <h2 className="type-overline px-1 text-inkMuted">Sécurité du Mode Développeur</h2>
            <Card className="p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3.5">
                <div className="flex items-center gap-2.5">
                  <div className="flex h-8 w-8 items-center justify-center rounded-inner border border-accent/30 bg-accent/15 text-accent">
                    <KeyRound className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="type-section text-ink">Mot de passe développeur</div>
                    <p className="type-caption text-inkMuted">
                      Hash PBKDF2-HMAC-SHA256 (100 000 itérations, sel CSPRNG) ·{" "}
                      <span className="font-mono">config/dev_auth.json</span>
                    </p>
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  <button
                    type="button"
                    onClick={() => setShowPw((v) => !v)}
                    className="press-tactile inline-flex items-center gap-1 rounded-md border border-white/10 bg-white/5 px-2 py-1 text-[11px] text-inkMuted hover:text-ink"
                  >
                    {showPw ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
                    {showPw ? "Masquer" : "Afficher"}
                  </button>
                  <span
                    className={`inline-flex items-center gap-1.5 rounded-md border px-2 py-1 text-[11px] font-medium ${
                      authStatus?.is_custom_password
                        ? "border-statusOk/35 bg-statusOk/15 text-statusOk"
                        : "border-statusWarn/35 bg-statusWarn/15 text-statusWarn"
                    }`}
                  >
                    <ShieldCheck className="h-3.5 w-3.5" />
                    {authStatus?.is_custom_password ? "Personnalisé" : "Mot de passe initial"}
                  </span>
                </div>
              </div>

              <form
                onSubmit={handlePasswordSubmit}
                className="grid grid-cols-1 gap-3 sm:grid-cols-4 items-end"
                autoComplete="off"
              >
                <div>
                  <label className="block type-caption font-medium text-inkMuted mb-1">Actuel</label>
                  <input
                    type={showPw ? "text" : "password"}
                    value={curPw}
                    maxLength={64}
                    autoComplete="off"
                    onChange={(e) => setCurPw(e.target.value)}
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                  />
                </div>
                <div>
                  <label className="block type-caption font-medium text-inkMuted mb-1">
                    Nouveau (4–64)
                  </label>
                  <input
                    type={showPw ? "text" : "password"}
                    value={newPw}
                    maxLength={64}
                    autoComplete="off"
                    onChange={(e) => setNewPw(e.target.value)}
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                  />
                </div>
                <div>
                  <label className="block type-caption font-medium text-inkMuted mb-1">
                    Confirmer
                  </label>
                  <input
                    type={showPw ? "text" : "password"}
                    value={confirmPw}
                    maxLength={64}
                    autoComplete="off"
                    onChange={(e) => setConfirmPw(e.target.value)}
                    className="h-9 w-full rounded-inner border border-white/15 bg-canvas/90 px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                  />
                </div>
                <Button
                  type="submit"
                  variant="primary"
                  size="md"
                  loading={pwBusy}
                  disabled={!curPw || !pwLenOk || !pwMatchOk}
                >
                  Mettre à jour
                </Button>
              </form>

              {(newPw.length > 0 || confirmPw.length > 0) && (
                <div className="mt-2.5 flex flex-wrap items-center gap-3 type-caption">
                  <span className={pwLenOk ? "text-statusOk" : "text-inkMuted"}>
                    {pwLenOk ? "✓" : "○"} 4 à 64 caractères
                  </span>
                  <span className={pwMatchOk ? "text-statusOk" : "text-inkMuted"}>
                    {pwMatchOk ? "✓" : "○"} Confirmation identique
                  </span>
                </div>
              )}

              {pwFeedback && (
                <div
                  className={`mt-3 flex items-center gap-2 rounded-inner border px-3 py-2 text-xs ${
                    pwFeedback.ok
                      ? "border-statusOk/40 bg-statusOk/15 text-statusOk"
                      : "border-statusErr/40 bg-statusErr/15 text-statusErr"
                  }`}
                >
                  {pwFeedback.ok ? (
                    <CheckCircle2 className="h-4 w-4 shrink-0" />
                  ) : (
                    <AlertCircle className="h-4 w-4 shrink-0" />
                  )}
                  <span>{pwFeedback.msg}</span>
                </div>
              )}
            </Card>
          </section>
        </div>
      ) : (
        /* Dedicated Validated JSON Editor View */
        <Card className="p-4 flex flex-col">
          <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
            <div className="flex items-center gap-2">
              <h2 className="type-section text-ink">Éditeur JSON synchronisé</h2>
              <span
                className={`inline-flex items-center rounded-md border px-2 py-0.5 text-[10px] font-mono ${
                  jsonErr
                    ? "border-statusErr/40 bg-statusErr/15 text-statusErr"
                    : "border-statusOk/35 bg-statusOk/15 text-statusOk"
                }`}
              >
                {jsonErr ? "Invalide" : "Valide"}
              </span>
            </div>
            <div className="flex items-center gap-1.5">
              <Button
                variant="ghost"
                size="sm"
                disabled={Boolean(jsonErr)}
                onClick={handleFormatJson}
              >
                <Braces className="h-3.5 w-3.5" />
                Formater
              </Button>
              <Button variant="ghost" size="sm" onClick={handleCopyJson}>
                <Copy className="h-3.5 w-3.5" />
                Copier
              </Button>
            </div>
          </div>

          <textarea
            value={jsonText}
            onChange={(e) => handleJsonChange(e.target.value)}
            spellCheck={false}
            className={`min-h-[380px] w-full resize-none rounded-inner border bg-canvas/90 p-3.5 font-mono text-xs leading-relaxed text-ink focus:outline-none ${
              jsonErr
                ? "border-statusErr/60 focus:border-statusErr"
                : "border-white/15 focus:border-accent"
            }`}
          />

          {jsonErr && (
            <div className="mt-2.5 flex items-center gap-2 rounded-inner border border-statusErr/40 bg-statusErr/15 px-3 py-2 text-xs text-statusErr">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{jsonErr}</span>
            </div>
          )}
        </Card>
      )}

      {/* Floating Translucent Unsaved-Changes Pill (only appears when isDirty) */}
      <AnimatePresence>
        {(isDirty || jsonErr) && (
          <motion.div
            key="unsaved-floating-bar"
            initial={{ opacity: 0, y: 20, scale: 0.95 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 18, scale: 0.95 }}
            transition={SPRING_SHEET}
            className="fixed bottom-4 left-1/2 -translate-x-1/2 z-40"
          >
            <div className="material-pill flex items-center gap-3 rounded-2xl px-4 py-2 text-xs">
              <span
                className={`h-2 w-2 rounded-full ${
                  jsonErr ? "bg-statusErr" : "bg-statusWarn"
                }`}
              />
              <span className="font-medium text-ink whitespace-nowrap">
                {jsonErr ? "Corrige l'erreur JSON" : "Modifications non enregistrées"}
              </span>
              <div className="flex items-center gap-1.5 pl-1">
                <Button variant="ghost" size="sm" onClick={handleDiscard}>
                  Annuler
                </Button>
                <Button
                  variant="primary"
                  size="sm"
                  loading={saving}
                  disabled={Boolean(jsonErr) || !isDirty}
                  onClick={handleSave}
                >
                  {!saving && <Save className="h-3.5 w-3.5" />}
                  Sauvegarder
                  <Kbd>Ctrl+S</Kbd>
                </Button>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
