import { useEffect, useState } from "react";
import { Save, RotateCcw, CheckCircle2, AlertCircle, ShieldCheck, KeyRound } from "lucide-react";
import type { BotConfig, DevAuthStatus } from "../lib/types";
import { DEFAULT_CONFIG } from "../lib/tauri";
import { Button, Card, SwitchRow } from "../components/ui/Primitives";

interface SettingsViewProps {
  config: BotConfig;
  authStatus: DevAuthStatus | null;
  onSave: (cfg: BotConfig) => Promise<string>;
  onChangePassword: (currentPw: string, newPw: string) => Promise<string>;
}

export function SettingsView({ config, authStatus, onSave, onChangePassword }: SettingsViewProps) {
  const [draft, setDraft] = useState<BotConfig>(config);
  const [jsonText, setJsonText] = useState(() => JSON.stringify(config, null, 2));
  const [jsonErr, setJsonErr] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<{ ok: boolean; msg: string } | null>(null);

  const [curPw, setCurPw] = useState("");
  const [newPw, setNewPw] = useState("");
  const [confirmPw, setConfirmPw] = useState("");
  const [pwFeedback, setPwFeedback] = useState<{ ok: boolean; msg: string } | null>(null);
  const [pwBusy, setPwBusy] = useState(false);

  useEffect(() => {
    setDraft(config);
    setJsonText(JSON.stringify(config, null, 2));
    setJsonErr(null);
  }, [config]);

  const updateField = <K extends keyof BotConfig>(key: K, val: BotConfig[K]) => {
    const next = { ...draft, [key]: val };
    setDraft(next);
    setJsonText(JSON.stringify(next, null, 2));
    setJsonErr(null);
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
        (typeof parsed.default_matches !== "number" || parsed.default_matches < 0 || parsed.default_matches > 999)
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

  const handleSave = async () => {
    if (jsonErr) return;
    try {
      const path = await onSave(draft);
      setFeedback({ ok: true, msg: `Configuration enregistrée (${path})` });
    } catch (e) {
      setFeedback({ ok: false, msg: String(e) });
    }
    window.setTimeout(() => setFeedback(null), 3500);
  };

  const handleReset = () => {
    setDraft(DEFAULT_CONFIG);
    setJsonText(JSON.stringify(DEFAULT_CONFIG, null, 2));
    setJsonErr(null);
  };

  const handlePasswordSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (newPw.length < 4 || newPw.length > 64) {
      setPwFeedback({ ok: false, msg: "Le nouveau mot de passe doit contenir entre 4 et 64 caractères." });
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
      setPwFeedback({ ok: true, msg });
    } catch (err) {
      setPwFeedback({ ok: false, msg: String(err instanceof Error ? err.message : err) });
    } finally {
      setPwBusy(false);
    }
  };

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
        {/* Visual Config Form */}
        <Card className="p-4 lg:col-span-6 space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-semibold text-ink">Paramètres du bot</h2>
              <p className="text-xs text-inkMuted">Écriture validée dans config/dashboard_config.json</p>
            </div>
            <Button variant="ghost" size="sm" onClick={handleReset}>
              <RotateCcw className="h-3.5 w-3.5" />
              Défaut
            </Button>
          </div>

          <div className="space-y-3">
            <div>
              <label className="block text-xs font-medium text-inkMuted mb-1">
                Dossier racine du bot (contient run_tablet.py)
              </label>
              <input
                type="text"
                value={draft.bot_root}
                onChange={(e) => updateField("bot_root", e.target.value)}
                className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
              />
            </div>

            <div className="grid grid-cols-3 gap-2.5">
              <div>
                <label className="block text-xs font-medium text-inkMuted mb-1">Planner</label>
                <select
                  value={draft.planner}
                  onChange={(e) => updateField("planner", e.target.value as BotConfig["planner"])}
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-2 text-xs text-ink focus:border-accent focus:outline-none"
                >
                  <option value="expectimax">expectimax</option>
                  <option value="search">search</option>
                  <option value="greedy">greedy</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-inkMuted mb-1">Transport</label>
                <select
                  value={draft.transport}
                  onChange={(e) => updateField("transport", e.target.value as BotConfig["transport"])}
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-2 text-xs text-ink focus:border-accent focus:outline-none"
                >
                  <option value="auto">auto</option>
                  <option value="scrcpy">scrcpy</option>
                  <option value="adb">adb</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-inkMuted mb-1">Matchs (0 = ∞)</label>
                <input
                  type="number"
                  min={0}
                  max={999}
                  value={draft.default_matches}
                  onChange={(e) => updateField("default_matches", Math.max(0, Math.min(999, Number(e.target.value) || 0)))}
                  className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-2.5 font-mono text-xs text-ink focus:border-accent focus:outline-none"
                />
              </div>
            </div>

            <div className="border-t border-borderSubtle pt-2 divide-y divide-borderSubtle/50">
              <SwitchRow
                checked={draft.record_flight}
                onChange={(v) => updateField("record_flight", v)}
                label="FlightRecorder (boîte noire visuelle)"
                description="Enregistre les keyframes JPEG annotées + events.jsonl"
              />
              <SwitchRow
                checked={draft.auto_search}
                onChange={(v) => updateField("auto_search", v)}
                label="Auto-recherche « Batalla »"
                description="Enchaîne automatiquement les matchs depuis le lobby"
              />
              <SwitchRow
                checked={draft.collect_dataset}
                onChange={(v) => updateField("collect_dataset", v)}
                label="Collecter dataset ONNX"
                description="Enregistre les crops SIFT vérifiés dans dataset/"
              />
            </div>

            <div className="border-t border-borderSubtle pt-2 divide-y divide-borderSubtle/50">
              <SwitchRow
                checked={draft.notify_on_error}
                onChange={(v) => updateField("notify_on_error", v)}
                label="Notifications Windows sur erreur / crash"
                description="Alerte native si le bot plante ou perd la connexion"
              />
              <SwitchRow
                checked={draft.start_minimized}
                onChange={(v) => updateField("start_minimized", v)}
                label="Lancer réduit"
                description="Démarre l'application en fenêtre réduite"
              />
              <SwitchRow
                checked={draft.high_contrast}
                onChange={(v) => updateField("high_contrast", v)}
                label="Mode contraste renforcé"
                description="Bordures et séparateurs plus nets sur écran sombre"
              />
            </div>
          </div>
        </Card>

        {/* Validated JSON Editor */}
        <Card className="p-4 lg:col-span-6 flex flex-col">
          <div className="flex items-center justify-between mb-2">
            <div>
              <h2 className="text-sm font-semibold text-ink">Éditeur JSON synchronisé</h2>
              <p className="text-xs text-inkMuted">Validation stricte avant sauvegarde</p>
            </div>
            <Button variant="primary" size="md" disabled={Boolean(jsonErr)} onClick={handleSave}>
              <Save className="h-4 w-4" />
              Sauvegarder
            </Button>
          </div>

          <textarea
            value={jsonText}
            onChange={(e) => handleJsonChange(e.target.value)}
            spellCheck={false}
            className="flex-1 min-h-[340px] w-full resize-none rounded-md border border-borderSubtle bg-canvas p-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
          />

          {jsonErr && (
            <div className="mt-2.5 flex items-center gap-2 rounded-md border border-statusErr/40 bg-statusErr/10 px-3 py-2 text-xs text-statusErr">
              <AlertCircle className="h-4 w-4 shrink-0" />
              <span>{jsonErr}</span>
            </div>
          )}

          {feedback && (
            <div
              className={`mt-2.5 flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
                feedback.ok
                  ? "border-statusOk/40 bg-statusOk/10 text-statusOk"
                  : "border-statusErr/40 bg-statusErr/10 text-statusErr"
              }`}
            >
              {feedback.ok ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <AlertCircle className="h-4 w-4 shrink-0" />}
              <span>{feedback.msg}</span>
            </div>
          )}
        </Card>
      </div>

      {/* Developer Mode Password Security Card */}
      <Card className="p-4">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
          <div className="flex items-center gap-2">
            <KeyRound className="h-4 w-4 text-accent" />
            <div>
              <h2 className="text-sm font-semibold text-ink">Sécurité du Mode Développeur</h2>
              <p className="text-xs text-inkMuted">
                Hash PBKDF2-HMAC-SHA256 (100 000 itérations, sel CSPRNG) stocké hors Git dans config/dev_auth.json
              </p>
            </div>
          </div>
          <span
            className={`inline-flex items-center gap-1.5 rounded border px-2 py-0.5 text-[11px] font-medium ${
              authStatus?.is_custom_password
                ? "border-statusOk/40 bg-statusOk/10 text-statusOk"
                : "border-statusWarn/40 bg-statusWarn/10 text-statusWarn"
            }`}
          >
            <ShieldCheck className="h-3.5 w-3.5" />
            {authStatus?.is_custom_password ? "Mot de passe personnalisé" : "Mot de passe initial actif"}
          </span>
        </div>

        <form onSubmit={handlePasswordSubmit} className="grid grid-cols-1 gap-3 md:grid-cols-4 items-end" autoComplete="off">
          <div>
            <label className="block text-xs font-medium text-inkMuted mb-1">Mot de passe actuel</label>
            <input
              type="password"
              value={curPw}
              maxLength={64}
              autoComplete="off"
              onChange={(e) => setCurPw(e.target.value)}
              className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-inkMuted mb-1">Nouveau (4–64 car.)</label>
            <input
              type="password"
              value={newPw}
              maxLength={64}
              autoComplete="off"
              onChange={(e) => setNewPw(e.target.value)}
              className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
            />
          </div>
          <div>
            <label className="block text-xs font-medium text-inkMuted mb-1">Confirmer</label>
            <input
              type="password"
              value={confirmPw}
              maxLength={64}
              autoComplete="off"
              onChange={(e) => setConfirmPw(e.target.value)}
              className="h-9 w-full rounded-md border border-borderSubtle bg-canvas px-3 font-mono text-xs text-ink focus:border-accent focus:outline-none"
            />
          </div>
          <Button type="submit" variant="primary" size="md" disabled={pwBusy || !curPw || !newPw || !confirmPw}>
            Mettre à jour
          </Button>
        </form>

        {pwFeedback && (
          <div
            className={`mt-3 flex items-center gap-2 rounded-md border px-3 py-2 text-xs ${
              pwFeedback.ok
                ? "border-statusOk/40 bg-statusOk/10 text-statusOk"
                : "border-statusErr/40 bg-statusErr/10 text-statusErr"
            }`}
          >
            {pwFeedback.ok ? <CheckCircle2 className="h-4 w-4 shrink-0" /> : <AlertCircle className="h-4 w-4 shrink-0" />}
            <span>{pwFeedback.msg}</span>
          </div>
        )}
      </Card>
    </div>
  );
}
