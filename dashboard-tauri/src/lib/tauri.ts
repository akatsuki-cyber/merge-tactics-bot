import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import type {
  AuditReport,
  AuthVerifyResult,
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BugRegistryPayload,
  BugStatus,
  DevAuthStatus,
  DeviceInfo,
  DirtySession,
  LogEntry,
  MatchRecord,
  NewBugInput,
  PrereqItem,
  SupportBundleResult,
} from "./types";
import { FALLBACK_BUG_REGISTRY } from "./bugsFallback";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export const DEFAULT_CONFIG: BotConfig = {
  bot_root: ".",
  planner: "expectimax",
  transport: "auto",
  ruler: "royale_king",
  default_matches: 5,
  record_flight: true,
  auto_search: true,
  collect_dataset: false,
  start_minimized: false,
  notify_on_error: true,
  high_contrast: false,
  dev_mode: false,
  adb_serial: null,
  theme: "dark",
  language: "fr",
  overnight_mode: false,
  min_battery: 15,
  max_hours: 6,
  max_temp_c: 43,
  minimize_to_tray: true,
  onboarding_done: false,
};

export const MOCK_DEVICES: DeviceInfo[] = [
  {
    serial: "DEMO-TAB-001",
    state: "device",
    model: "Galaxy Tab S9",
    is_emulator: false,
    battery_pct: 84,
    temp_c: 34.0,
  },
];

export const MOCK_PREREQS: PrereqItem[] = [
  { id: "python", label: "Python (.venv + libs)", ok: true, optional: false, detail: "Environnement .venv prêt (numpy, cv2, av, onnxruntime)" },
  { id: "script", label: "Script bot", ok: true, optional: false, detail: "run_tablet.py présent" },
  { id: "adb", label: "ADB / Appareil Android", ok: true, optional: false, detail: "Connecté : Galaxy Tab S9 [DEMO-TAB-001] (84% · 34°C)" },
  { id: "scrcpy", label: "scrcpy (flux H.264)", ok: true, optional: true, detail: "Actif (contrôle binaire rapide)" },
  { id: "fastfight", label: "FastFight 2D Hex (Rust)", ok: true, optional: true, detail: "sim/bin/fastfight.exe actif (~7 400 combats/s)" },
  { id: "models", label: "Modèles IA Stockfish (P1–P5)", ok: true, optional: true, detail: "6/6 actifs · Spatial:OK · VNet:OK · Policy:OK · Crop:OK · Shop:OK · Surr:OK" },
];

export const MOCK_HISTORY: MatchRecord[] = [
  {
    id: "mock-5",
    timestamp: "12-25 16:32",
    place: 2,
    modifier: "invita_la_casa",
    round: "R6",
    duration_s: 300,
    stars_2plus: 9,
    stars_3: 5,
    synergies: ["ranger(4)", "noble(2)", "forest(2)", "tank(2)"],
  },
  {
    id: "mock-4",
    timestamp: "12-25 16:27",
    place: 3,
    modifier: "negocios_fructiferos",
    round: "R4",
    duration_s: 184,
    stars_2plus: 5,
    stars_3: 1,
    synergies: ["warrior(2)", "forest(2)", "undead(2)"],
  },
  {
    id: "mock-3",
    timestamp: "12-25 16:23",
    place: 1,
    modifier: "orbes_por_doquier",
    round: "R3",
    duration_s: 178,
    stars_2plus: 1,
    stars_3: 0,
    synergies: ["blaster(2)", "goblin(2)"],
  },
  {
    id: "mock-2",
    timestamp: "12-25 16:20",
    place: 3,
    modifier: "el_banco_de_pandora",
    round: "R8",
    duration_s: 441,
    stars_2plus: 8,
    stars_3: 3,
    synergies: ["forest(4)", "ranger(2)", "noble(2)"],
  },
  {
    id: "mock-1",
    timestamp: "12-25 16:13",
    place: 4,
    modifier: "ultimo_esfuerzo",
    round: "R4",
    duration_s: 185,
    stars_2plus: 5,
    stars_3: 0,
    synergies: ["ace(2)", "clan(2)", "tank(2)"],
  },
];

export const MOCK_LOGS: LogEntry[] = [
  { id: 1, ts: "16:10:02", level: "INFO", tag: "SCRCPY", message: "INFO: [SCRCPY] live H.264 stream active (900x1600 @ 30fps, binary-control)" },
  { id: 2, ts: "16:10:03", level: "INFO", tag: "YOLO", message: "INFO: [YOLO] UnitCropClassifier & YoloBoardDetector ready (onnxruntime, 29 classes)" },
  { id: 3, ts: "16:10:04", level: "INFO", tag: "BOT", message: "INFO: [BOT] season 12 | ruler: Royale King | planner: expectimax | surrogate: ON" },
  { id: 4, ts: "16:14:21", level: "INFO", tag: "ITEM", message: "INFO: [ITEM] equipped equipment_axe -> golden_knight (0, 2) (diff=27.8)" },
  { id: 5, ts: "16:18:10", level: "WARN", tag: "NET", message: "WARNING: [NET] Conexión perdida popup detected (TM=0.99) -> tapping Reintentar" },
];

// Browser-preview PBKDF2-HMAC-SHA256 verification (same salted hash as Rust backend, zero plaintext password)
const BROWSER_AUTH = {
  saltHex: "4d54426f7453313244657653616c7431",
  hashHex: "c3e9aea9bf993e78dcc310ebccfcc11c49cf8f6b8f8c9e4c3b24706bbf5acdde",
  iterations: 100_000,
  isCustom: false,
  unlocked: false,
  failed: 0,
  lockedUntilMs: 0,
};

function hexToBytes(hex: string): Uint8Array {
  const arr = new Uint8Array(hex.length / 2);
  for (let i = 0; i < arr.length; i += 1) {
    arr[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return arr;
}

function bytesToHex(bytes: Uint8Array): string {
  return Array.from(bytes)
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function constantTimeEqual(a: Uint8Array, b: Uint8Array): boolean {
  if (a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a[i] ^ b[i];
  }
  return diff === 0;
}

async function derivePbkdf2Sha256(password: string, saltHex: string, iterations: number): Promise<Uint8Array> {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey("raw", enc.encode(password), "PBKDF2", false, ["deriveBits"]);
  const saltBytes = hexToBytes(saltHex);
  const bits = await crypto.subtle.deriveBits(
    { name: "PBKDF2", salt: saltBytes.buffer as ArrayBuffer, iterations, hash: "SHA-256" },
    key,
    256
  );
  return new Uint8Array(bits);
}

function hasControlChars(s: string): boolean {
  for (let i = 0; i < s.length; i += 1) {
    const code = s.charCodeAt(i);
    if (code < 0x20 || code === 0x7f) return true;
  }
  return false;
}

export async function apiGetDevAuthStatus(): Promise<DevAuthStatus> {
  if (!isTauriRuntime()) {
    const locked = Math.max(0, Math.ceil((BROWSER_AUTH.lockedUntilMs - Date.now()) / 1000));
    return {
      unlocked: BROWSER_AUTH.unlocked,
      is_custom_password: BROWSER_AUTH.isCustom,
      locked_secs: locked,
    };
  }
  return invoke<DevAuthStatus>("get_dev_auth_status");
}

export async function apiVerifyDevPassword(password: string): Promise<AuthVerifyResult> {
  if (!isTauriRuntime()) {
    const now = Date.now();
    if (BROWSER_AUTH.lockedUntilMs > now) {
      const secs = Math.ceil((BROWSER_AUTH.lockedUntilMs - now) / 1000);
      return {
        ok: false,
        locked_secs: secs,
        remaining_attempts: 0,
        message: `Trop de tentatives. Réessaie dans ${secs} s.`,
      };
    }
    if (password.length < 4 || password.length > 64 || hasControlChars(password)) {
      return {
        ok: false,
        locked_secs: 0,
        remaining_attempts: Math.max(0, 5 - BROWSER_AUTH.failed),
        message: "Le mot de passe doit contenir entre 4 et 64 caractères valides.",
      };
    }
    const derived = await derivePbkdf2Sha256(password, BROWSER_AUTH.saltHex, BROWSER_AUTH.iterations);
    const expected = hexToBytes(BROWSER_AUTH.hashHex);
    if (constantTimeEqual(derived, expected)) {
      BROWSER_AUTH.unlocked = true;
      BROWSER_AUTH.failed = 0;
      BROWSER_AUTH.lockedUntilMs = 0;
      return {
        ok: true,
        locked_secs: 0,
        remaining_attempts: 5,
        message: "Mode Développeur déverrouillé.",
      };
    }
    BROWSER_AUTH.failed += 1;
    if (BROWSER_AUTH.failed >= 5) {
      BROWSER_AUTH.lockedUntilMs = now + 30_000;
      return {
        ok: false,
        locked_secs: 30,
        remaining_attempts: 0,
        message: "Mot de passe incorrect. Accès bloqué pendant 30 s.",
      };
    }
    const rem = 5 - BROWSER_AUTH.failed;
    return {
      ok: false,
      locked_secs: 0,
      remaining_attempts: rem,
      message: `Mot de passe incorrect (${rem} essai(s) restant(s)).`,
    };
  }
  return invoke<AuthVerifyResult>("verify_dev_password", { password });
}

export async function apiLockDevMode(): Promise<void> {
  if (!isTauriRuntime()) {
    BROWSER_AUTH.unlocked = false;
    return;
  }
  await invoke("lock_dev_mode");
}

export async function apiChangeDevPassword(
  currentPassword: string,
  newPassword: string
): Promise<string> {
  if (!isTauriRuntime()) {
    if (!BROWSER_AUTH.unlocked) throw new Error("Déverrouille d'abord le Mode Développeur.");
    if (newPassword.length < 4 || newPassword.length > 64 || hasControlChars(newPassword)) {
      throw new Error("Le nouveau mot de passe doit contenir entre 4 et 64 caractères valides.");
    }
    const curDerived = await derivePbkdf2Sha256(currentPassword, BROWSER_AUTH.saltHex, BROWSER_AUTH.iterations);
    if (!constantTimeEqual(curDerived, hexToBytes(BROWSER_AUTH.hashHex))) {
      throw new Error("Le mot de passe actuel est incorrect.");
    }
    const salt = new Uint8Array(16);
    crypto.getRandomValues(salt);
    const saltHex = bytesToHex(salt);
    const nextDerived = await derivePbkdf2Sha256(newPassword, saltHex, BROWSER_AUTH.iterations);
    BROWSER_AUTH.saltHex = saltHex;
    BROWSER_AUTH.hashHex = bytesToHex(nextDerived);
    BROWSER_AUTH.isCustom = true;
    return "Mot de passe mis à jour pour cet aperçu (PBKDF2-SHA256 salé).";
  }
  return invoke<string>("change_dev_password", { currentPassword, newPassword });
}

// In-memory mutable mirror for standalone browser preview (outside Tauri desktop)
let browserBugRegistry: BugRegistryPayload = {
  ...FALLBACK_BUG_REGISTRY,
  bugs: FALLBACK_BUG_REGISTRY.bugs.map((b) => ({ ...b })),
  sessions: FALLBACK_BUG_REGISTRY.sessions.map((s) => ({ ...s })),
  source: "live",
};

const CAT_META: Record<NewBugInput["category"], { label: string; prefix: string }> = {
  board: { label: "Plateau & Swaps", prefix: "BRD" },
  shop: { label: "Shop & Économie", prefix: "SHP" },
  vision: { label: "Vision & Étoiles", prefix: "VIS" },
  equip_net: { label: "Équipements & Réseau", prefix: "EQP" },
};

export async function apiGetBugRegistry(): Promise<BugRegistryPayload> {
  if (!isTauriRuntime()) {
    return {
      ...browserBugRegistry,
      bugs: browserBugRegistry.bugs.map((b) => ({ ...b })),
      sessions: browserBugRegistry.sessions.map((s) => ({ ...s })),
    };
  }
  return invoke<BugRegistryPayload>("get_bug_registry");
}

export async function apiUpdateBugStatus(
  bugId: string,
  newStatus: BugStatus
): Promise<BugRegistryPayload> {
  if (!isTauriRuntime()) {
    if (!BROWSER_AUTH.unlocked) throw new Error("Déverrouille le Mode Développeur.");
    browserBugRegistry = {
      ...browserBugRegistry,
      updated_at: new Date().toISOString().slice(0, 16).replace("T", " "),
      bugs: browserBugRegistry.bugs.map((b) =>
        b.id === bugId ? { ...b, status: newStatus } : b
      ),
    };
    return apiGetBugRegistry();
  }
  return invoke<BugRegistryPayload>("update_bug_status", { bugId, newStatus });
}

export async function apiAddBugEntry(input: NewBugInput): Promise<BugRegistryPayload> {
  if (!isTauriRuntime()) {
    if (!BROWSER_AUTH.unlocked) throw new Error("Déverrouille le Mode Développeur.");
    const meta = CAT_META[input.category];
    const maxNum = browserBugRegistry.bugs.reduce((acc, b) => {
      const m = b.id.startsWith(`${meta.prefix}-`) ? parseInt(b.id.slice(meta.prefix.length + 1), 10) : 0;
      return Number.isFinite(m) && m > acc ? m : acc;
    }, 0);
    const nextId = `${meta.prefix}-${String(maxNum + 1).padStart(2, "0")}`;
    const now = new Date();
    const shortTs = `${String(now.getDate()).padStart(2, "0")}/${String(now.getMonth() + 1).padStart(2, "0")} ${String(now.getHours()).padStart(2, "0")}:${String(now.getMinutes()).padStart(2, "0")}`;
    browserBugRegistry = {
      ...browserBugRegistry,
      updated_at: now.toISOString().slice(0, 16).replace("T", " "),
      bugs: [
        {
          id: nextId,
          category: input.category,
          category_label: meta.label,
          status: "open",
          severity: input.severity,
          title: input.title.trim(),
          symptom: input.symptom.trim(),
          occurrences: 1,
          last_seen: shortTs,
          fix_summary: "En attente d'investigation.",
          tech_ref: input.tech_ref.trim() || "À investiguer",
        },
        ...browserBugRegistry.bugs,
      ],
    };
    return apiGetBugRegistry();
  }
  return invoke<BugRegistryPayload>("add_bug_entry", { input });
}

let mockStartedAtMs: number | null = null;

export async function apiGetBotStatus(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return { state: "stopped", pid: null, started_at_ms: null, message: "Prêt (aperçu navigateur)" };
  }
  return invoke<BotStatusPayload>("get_bot_status");
}

export async function apiStartBot(config: BotConfig): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    mockStartedAtMs = Date.now();
    return {
      state: "running",
      pid: 4242,
      started_at_ms: mockStartedAtMs,
      message: `Actif (mock) · ${config.planner} / ${config.transport}`,
    };
  }
  return invoke<BotStatusPayload>("start_bot", { overrideConfig: config });
}

export async function apiStopBot(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    mockStartedAtMs = null;
    return { state: "stopped", pid: null, started_at_ms: null, message: "Bot arrêté proprement · résolution restaurée" };
  }
  return invoke<BotStatusPayload>("stop_bot");
}

export async function apiPauseBot(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return {
      state: "paused",
      pid: 4242,
      started_at_ms: mockStartedAtMs ?? Date.now(),
      message: "En pause (actions suspendues jusqu'à la reprise)",
    };
  }
  return invoke<BotStatusPayload>("pause_bot");
}

export async function apiResumeBot(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return {
      state: "running",
      pid: 4242,
      started_at_ms: mockStartedAtMs ?? Date.now(),
      message: "Actif (PID 4242) · reprise",
    };
  }
  return invoke<BotStatusPayload>("resume_bot");
}

export async function apiCheckPrereqs(): Promise<PrereqItem[]> {
  if (!isTauriRuntime()) return MOCK_PREREQS;
  return invoke<PrereqItem[]>("check_prerequisites");
}

export async function apiListDevices(): Promise<DeviceInfo[]> {
  if (!isTauriRuntime()) return MOCK_DEVICES;
  return invoke<DeviceInfo[]>("list_devices");
}

export async function apiAdbWifiConnect(address: string): Promise<string> {
  if (!isTauriRuntime()) return `Connecté en Wi-Fi à ${address} (aperçu)`;
  return invoke<string>("adb_wifi_connect", { address });
}

export async function apiAdbWifiPair(address: string, code: string): Promise<string> {
  if (!isTauriRuntime()) return `Appareil associé sur ${address} (aperçu)`;
  return invoke<string>("adb_wifi_pair", { address, code });
}

export async function apiLaunchClashRoyale(): Promise<string> {
  if (!isTauriRuntime()) return "Clash Royale lancé sur l'appareil (aperçu).";
  return invoke<string>("launch_clash_royale");
}

export async function apiCaptureTestFrame(): Promise<string> {
  if (!isTauriRuntime()) {
    // Lightweight inline SVG preview for browser mock mode
    const svg = encodeURIComponent(
      `<svg xmlns='http://www.w3.org/2000/svg' width='270' height='480' viewBox='0 0 270 480'><rect width='270' height='480' fill='#15171d'/><rect x='20' y='24' width='230' height='432' rx='18' fill='#1e2129' stroke='#32ade6' stroke-opacity='0.5'/><text x='135' y='225' fill='#f5f5f7' font-family='sans-serif' font-size='15' font-weight='bold' text-anchor='middle'>Aperçu Écran Live</text><text x='135' y='252' fill='#989ea9' font-family='sans-serif' font-size='12' text-anchor='middle'>900×1600 · Clash Royale</text></svg>`
    );
    return `data:image/svg+xml;utf8,${svg}`;
  }
  return invoke<string>("capture_test_frame");
}

export async function apiExportSupportBundle(): Promise<SupportBundleResult> {
  if (!isTauriRuntime()) {
    return {
      path: "logs/support_bundle_mock/",
      summary_text: "=== Merge Tactics Control — Diagnostic Anonymisé (aperçu) ===\nVersion: v1.0.0 | Statut: Prêt",
    };
  }
  return invoke<SupportBundleResult>("export_support_bundle");
}

export async function apiGetDirtySession(): Promise<DirtySession | null> {
  if (!isTauriRuntime()) return null;
  return invoke<DirtySession | null>("get_dirty_session");
}

export async function apiRecoverDirtySession(): Promise<string> {
  if (!isTauriRuntime()) return "Résolution et veille écran restaurées (aperçu).";
  return invoke<string>("recover_dirty_session");
}

export async function apiDismissDirtySession(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("dismiss_dirty_session");
}

export async function apiPickFolderDialog(defaultPath?: string): Promise<string | null> {
  if (!isTauriRuntime()) return null;
  const selected = await openDialog({
    title: "Sélectionner le dossier du bot (contenant run_tablet.py)",
    directory: true,
    multiple: false,
    defaultPath: defaultPath && defaultPath !== "." ? defaultPath : undefined,
  });
  return typeof selected === "string" ? selected : null;
}

export async function apiGetMatchHistory(limit = 200): Promise<MatchRecord[]> {
  if (!isTauriRuntime()) return MOCK_HISTORY;
  const rows = await invoke<MatchRecord[]>("get_match_history", { limit });
  return rows;
}

export async function apiRunAutoAudit(lastMatches = 5): Promise<AuditReport> {
  if (!isTauriRuntime()) {
    return {
      kpis: { matches_audited: 5, top1: 1, top2: 2, top1_rate: 0.2, top2_rate: 0.4, avg_place: 2.6, zero_tap_rate: 0.82, counts_by_severity: { P0: 0, P1: 2, P2: 0 } },
      findings: [
        { severity: "P1", code: "WASTED_ELIXIR_END", match_id: "mock-5", round: 5, detail: "Left 5 elixir unspent at R5 end (mock)" },
      ],
    };
  }
  return invoke<AuditReport>("run_auto_audit", { lastMatches });
}

export async function apiReadConfig(): Promise<BotConfig> {
  if (!isTauriRuntime()) return DEFAULT_CONFIG;
  return invoke<BotConfig>("read_config");
}

export async function apiSaveConfig(config: BotConfig): Promise<string> {
  if (!isTauriRuntime()) return "config/dashboard_config.json (mock)";
  return invoke<string>("save_config", { config });
}

export async function apiExportLogs(content: string): Promise<string> {
  if (!isTauriRuntime()) {
    const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `merge_tactics_logs_${Date.now()}.log`;
    a.click();
    URL.revokeObjectURL(url);
    return a.download;
  }
  return invoke<string>("export_logs", { content });
}

export async function apiResetTabletScreen(): Promise<string> {
  if (!isTauriRuntime()) {
    return "Résolution de la tablette réinitialisée (aperçu).";
  }
  return invoke<string>("reset_tablet_screen");
}

export async function apiOpenLogsFolder(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_logs_folder");
}

export async function subscribeBotEvents(handlers: {
  onStatus: (s: BotStatusPayload) => void;
  onLog: (l: LogEntry) => void;
  onMatch: (m: MatchRecord) => void;
  onError: (msg: string) => void;
  onProgress?: (p: BotProgressPayload) => void;
  onBugsUpdated?: (reg: BugRegistryPayload) => void;
  onPrereqsUpdated?: (items: PrereqItem[]) => void;
  onDevicesUpdated?: (devs: DeviceInfo[]) => void;
}): Promise<() => void> {
  if (!isTauriRuntime()) return () => {};
  const unlisteners: UnlistenFn[] = [];
  unlisteners.push(await listen<BotStatusPayload>("bot:status", (e) => handlers.onStatus(e.payload)));
  unlisteners.push(await listen<LogEntry>("bot:log", (e) => handlers.onLog(e.payload)));
  unlisteners.push(await listen<MatchRecord>("bot:match_summary", (e) => handlers.onMatch(e.payload)));
  unlisteners.push(await listen<string>("bot:error", (e) => handlers.onError(e.payload)));
  if (handlers.onProgress) {
    const cb = handlers.onProgress;
    unlisteners.push(await listen<BotProgressPayload>("bot:progress", (e) => cb(e.payload)));
  }
  if (handlers.onBugsUpdated) {
    const cb = handlers.onBugsUpdated;
    unlisteners.push(await listen<BugRegistryPayload>("bugs:updated", (e) => cb(e.payload)));
  }
  if (handlers.onPrereqsUpdated) {
    const cb = handlers.onPrereqsUpdated;
    unlisteners.push(await listen<PrereqItem[]>("prereqs:updated", (e) => cb(e.payload)));
  }
  if (handlers.onDevicesUpdated) {
    const cb = handlers.onDevicesUpdated;
    unlisteners.push(await listen<DeviceInfo[]>("devices:updated", (e) => cb(e.payload)));
  }
  return () => {
    for (const u of unlisteners) u();
  };
}
