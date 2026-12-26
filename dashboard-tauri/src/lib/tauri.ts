import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open as openDialog } from "@tauri-apps/plugin-dialog";
import type {
  AuditReport,
  AuthVerifyResult,
  AutopsyMatchDetail,
  AutopsyMatchSummary,
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BugRegistryPayload,
  BugStatus,
  CombatLabRequest,
  CombatLabResult,
  DevAuthStatus,
  DeviceInfo,
  DirtySession,
  LabTeam,
  LabUnit,
  LogEntry,
  LostRoundAnalysis,
  LostRoundSummary,
  MatchRecord,
  NewBugInput,
  ObservePayload,
  PlacementOptimizeResult,
  PrereqItem,
  SupportBundleResult,
} from "./types";
import { TROOP_MAP, computeActiveSynergies } from "./season12";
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
    place: 1,
    trophies: 16,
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
    trophies: -1,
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
    trophies: 18,
    modifier: "orbes_por_doquier",
    round: "R5",
    duration_s: 248,
    stars_2plus: 6,
    stars_3: 2,
    synergies: ["blaster(2)", "goblin(2)"],
  },
  {
    id: "mock-2",
    timestamp: "12-25 16:20",
    place: 2,
    trophies: 8,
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
    trophies: -14,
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

export async function apiGetBotProgress(): Promise<BotProgressPayload | null> {
  if (!isTauriRuntime()) return null;
  return invoke<BotProgressPayload | null>("get_bot_progress");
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
      summary_text: "=== Merge Tactics Control — Diagnostic Anonymisé (aperçu) ===\nVersion: v2.0.0 | Statut: Prêt",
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

export const MOCK_OBSERVE_PAYLOAD: ObservePayload = {
  phase: "deploy",
  round: 4,
  hp: 8,
  all_hps: [8, 9, 6, 4],
  elixir: 7,
  ruler: "royale_king",
  recommendation: "BUY musketeer(3) [merge]",
  rec_action: "buy",
  rec_unit: "musketeer",
  rec_tag: "merge",
  placement_tip: "Recule princess (ligne 2 -> ligne 4) face à Bandit ennemi",
  expected_trophies: 14.8,
  shop: [
    { name: "musketeer", cost: 3, is_merge: true, recommended: true },
    { name: "mega_knight", cost: 4, is_merge: false, recommended: false },
    { name: "spear_goblin", cost: 2, is_merge: false, recommended: false },
  ],
  board_units: [
    { name: "knight", star: 2, row: 0, col: 1 },
    { name: "valkyrie", star: 2, row: 0, col: 3 },
    { name: "musketeer", star: 2, row: 3, col: 0 },
    { name: "princess", star: 2, row: 1, col: 4 },
  ],
  bench_count: 2,
  board_count: 4,
};

export async function apiStartCoachMode(overrideConfig?: BotConfig): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    mockStartedAtMs = Date.now();
    return {
      state: "running",
      pid: 49210,
      started_at_ms: mockStartedAtMs,
      message: "Coach Live 0-clic actif (aperçu) · 0 tap, résolution native",
    };
  }
  return invoke<BotStatusPayload>("start_coach_mode", { overrideConfig: overrideConfig ?? null });
}

function mockTeamPower(
  units: LabUnit[],
  itemCount: number,
  modifier = "none",
  roundsLost = 0
): number {
  let p = itemCount * 1.4;
  for (const u of units) {
    const meta = TROOP_MAP[u.name];
    const cost = meta?.cost ?? 3;
    const starMult = u.star === 4 ? 5.2 : u.star === 3 ? 3.1 : u.star === 2 ? 1.75 : 1.0;
    let geo = 1.0;
    if (meta?.role === "back" && u.row <= 1) geo = 0.72;
    if (meta?.role === "front" && u.row >= 2) geo = 0.8;
    p += (0.85 + cost * 0.22) * starMult * geo;
  }
  const syns = computeActiveSynergies(units);
  for (const s of syns) {
    if (s.tier >= 6) p += 6.8;
    else if (s.tier >= 4) p += 3.4;
    else if (s.tier >= 2) p += 1.25;
  }
  if (modifier === "bebida_monstruosa") {
    p *= 1.04;
  } else if (modifier === "ultimo_esfuerzo" && roundsLost > 0) {
    p += Math.min(4, roundsLost) * 0.65;
  }
  return p;
}

export async function apiSimulateCombatLab(request: CombatLabRequest): Promise<CombatLabResult> {
  if (!isTauriRuntime()) {
    const t0 = performance.now();
    const trials = Math.max(1, Math.min(1000, request.trials || 200));
    const pA = mockTeamPower(
      request.team_a.units,
      request.team_a.items.length,
      request.modifier,
      request.team_a.rounds_lost ?? 0
    );
    const pB = mockTeamPower(
      request.team_b.units,
      request.team_b.items.length,
      request.modifier,
      request.team_b.rounds_lost ?? 0
    );
    const diff = pA - pB;
    const baseProb = 1 / (1 + Math.exp(-diff * 0.24));
    let winsA = 0;
    let winsB = 0;
    let draws = 0;
    let sumDmgA = 0;
    let sumDmgB = 0;
    const bins = Array<number>(15).fill(0);
    let seed = (request.base_seed ?? 1001) >>> 0;
    for (let i = 0; i < trials; i++) {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      const r = (seed & 0xffff) / 65536;
      if (Math.abs(r - baseProb) < 0.015) {
        draws += 1;
        bins[7] += 1;
      } else if (r < baseProb) {
        winsA += 1;
        const dmg = Math.min(7, Math.max(1, Math.round(1 + (baseProb - r) * 5.2)));
        sumDmgB += dmg;
        bins[7 + dmg] += 1;
      } else {
        winsB += 1;
        const dmg = Math.min(7, Math.max(1, Math.round(1 + (r - baseProb) * 5.2)));
        sumDmgA += dmg;
        bins[7 - dmg] += 1;
      }
    }
    const wr = (winsA + 0.5 * draws) / trials;
    const avgA = sumDmgA / trials;
    const avgB = sumDmgB / trials;
    return {
      trials,
      wins_a: winsA,
      wins_b: winsB,
      draws,
      win_rate_a: Math.round(wr * 10000) / 10000,
      avg_hp_delta: Math.round((avgB - avgA) * 100) / 100,
      avg_damage_to_a: Math.round(avgA * 100) / 100,
      avg_damage_to_b: Math.round(avgB * 100) / 100,
      avg_survivors_a: Math.round(wr * 3.1 * 100) / 100,
      avg_survivors_b: Math.round((1 - wr) * 3.1 * 100) / 100,
      avg_goblin_elixir_a: request.team_a.units.some((u) => u.name.includes("goblin")) ? 1.4 : 0,
      avg_duration_s: 11.4,
      dmg_bins: bins,
      elapsed_ms: Math.max(4.2, Math.round((performance.now() - t0) * 100) / 100),
    };
  }
  return invoke<CombatLabResult>("simulate_combat_lab", { request });
}

export async function apiOptimizePlacementLab(
  request: CombatLabRequest
): Promise<PlacementOptimizeResult> {
  if (!isTauriRuntime()) {
    const base = await apiSimulateCombatLab({ ...request, trials: 120 });
    const fCols = [2, 1, 3, 0, 4];
    const bCols = [0, 4, 2, 1, 3];
    let fi = 0;
    let mi = 0;
    let bi = 0;
    const used = new Set<string>();
    const optUnits: LabUnit[] = request.team_a.units.map((u) => {
      const role = TROOP_MAP[u.name]?.role ?? "mid";
      let r = role === "front" ? 0 : role === "back" ? 3 : 1;
      let c =
        role === "back"
          ? bCols[bi++ % bCols.length]
          : role === "front"
          ? fCols[fi++ % fCols.length]
          : fCols[mi++ % fCols.length];
      while (used.has(`${r},${c}`)) {
        c = (c + 1) % 5;
        if (used.has(`${r},${c}`)) r = (r + 1) % 4;
      }
      used.add(`${r},${c}`);
      return { ...u, row: r, col: c };
    });
    const best = await apiSimulateCombatLab({
      ...request,
      team_a: { ...request.team_a, units: optUnits },
      trials: 120,
    });
    const finalUnits = best.win_rate_a >= base.win_rate_a ? optUnits : request.team_a.units;
    const finalWr = Math.max(base.win_rate_a, best.win_rate_a);
    const delta = finalWr - base.win_rate_a;
    return {
      baseline_win_rate: base.win_rate_a,
      best_win_rate: finalWr,
      delta_win_rate: Math.round(delta * 10000) / 10000,
      best_units: finalUnits,
      evaluated_layouts: 36,
      elapsed_ms: 18.4,
      summary:
        delta > 0.005
          ? `Placement optimisé : +${(delta * 100).toFixed(1)}% de victoire (${(base.win_rate_a * 100).toFixed(1)}% → ${(finalWr * 100).toFixed(1)}%) sur 36 layouts.`
          : `Ton placement est déjà optimal (${(base.win_rate_a * 100).toFixed(1)}% sur 36 layouts).`,
    };
  }
  return invoke<PlacementOptimizeResult>("optimize_placement_lab", { request });
}

const MOCK_AUTOPSY_MATCHES: AutopsyMatchSummary[] = [
  {
    match_id: "20261225_184825_0326cf",
    timestamp: "2026-12-25 18:53:32",
    modifier: "invita_la_casa",
    ruler: "royale_king",
    final_place: 2,
    rounds_count: 6,
    hp_end: 2,
    has_flight_frames: true,
    frame_count: 4,
    anomaly_total: 2,
  },
  {
    match_id: "20261225_185332_e49027",
    timestamp: "2026-12-25 18:57:10",
    modifier: "negocios_fructiferos",
    ruler: "royale_king",
    final_place: 1,
    rounds_count: 5,
    hp_end: 7,
    has_flight_frames: true,
    frame_count: 3,
    anomaly_total: 0,
  },
];

const MOCK_AUTOPSY_DETAIL: AutopsyMatchDetail = {
  match_id: "20261225_184825_0326cf",
  modifier: "invita_la_casa",
  ruler: "royale_king",
  final_place: 2,
  summary_line: "place=2 | mod=invita_la_casa | R6 | 3*=3 | syns=['ranger(4)', 'forest(4)', 'noble(2)']",
  anomaly_counts: { item_equipped: 1, star3_clamp: 1 },
  rounds: [
    {
      round: 2,
      ts: "18:49:10",
      modifier: "invita_la_casa",
      ruler: "royale_king",
      hp_start: 10,
      hp_end: 8,
      hp_delta: -2,
      result: "loss",
      elixir_peak: 11,
      elixir_end: 2,
      all_hps: [8, 10, 9, 8],
      active_synergies: ["noble(2)", "ranger(2)"],
      buys: ["knight", "musketeer", "valkyrie"],
      sells: [],
      rewards_taken: ["equipment_sword"],
      copies: { knight: 2, musketeer: 2, valkyrie: 1 },
      board_map: { "0,1": "knight", "0,3": "valkyrie", "3,0": "musketeer" },
      scout_intel: { named_units: ["mega_knight", "bandit", "princess"] },
      decision_trace: [
        { elixir: 11, choice: "knight", tag: "merge", shop: [["knight", 2, true], ["pekka", 3, false], ["bomber", 2, false]] },
        { elixir: 9, choice: "musketeer", tag: "merge", shop: [["musketeer", 3, true], ["giant", 4, false], ["goblin", 2, false]] },
      ],
    },
    {
      round: 5,
      ts: "18:52:04",
      modifier: "invita_la_casa",
      ruler: "royale_king",
      hp_start: 6,
      hp_end: 2,
      hp_delta: -4,
      result: "loss",
      elixir_peak: 15,
      elixir_end: 0,
      all_hps: [2, 8, 4, 0],
      active_synergies: ["ranger(4)", "noble(2)", "forest(2)"],
      buys: ["musketeer", "magic_archer", "archer_queen"],
      sells: ["goblin"],
      rewards_taken: ["equipment_sword"],
      copies: { knight: 4, musketeer: 4, valkyrie: 2, magic_archer: 2, archer_queen: 2, dark_prince: 2 },
      board_map: {
        "0,1": "knight",
        "0,3": "valkyrie",
        "1,2": "dark_prince",
        "3,0": "musketeer",
        "3,4": "magic_archer",
        "2,2": "archer_queen",
      },
      scout_intel: { named_units: ["mega_knight", "pekka", "bandit", "princess", "firecracker"] },
      decision_trace: [
        { elixir: 15, choice: "musketeer", tag: "merge", shop: [["musketeer", 3, true], ["royal_ghost", 3, false], ["giant", 4, false]] },
        { elixir: 12, choice: "archer_queen", tag: "synergy", shop: [["archer_queen", 5, false], ["bomber", 2, false], ["archer", 2, false]] },
        { elixir: 2, choice: null, tag: "bellman_hold", shop: [["giant_skeleton", 3, false], ["witch", 4, false]] },
      ],
    },
  ],
  frames: [
    {
      filename: "R2_start.jpg",
      round: 2,
      tag: "start",
      elixir: 11,
      note: "Pivot R2 Royal Commission (+7 élixir)",
      board_map: { "0,1": "knight", "0,3": "valkyrie", "3,0": "musketeer" },
      onnx_board: [
        { name: "knight", star: 2, row: 0, col: 1, conf: 0.96 },
        { name: "valkyrie", star: 1, row: 0, col: 3, conf: 0.92 },
        { name: "musketeer", star: 2, row: 3, col: 0, conf: 0.94 },
      ],
    },
    {
      filename: "R5_end.jpg",
      round: 5,
      tag: "end",
      elixir: 0,
      note: "Fin déploiement R5 · Ranger(4) actif",
      board_map: {
        "0,1": "knight",
        "0,3": "valkyrie",
        "1,2": "dark_prince",
        "3,0": "musketeer",
        "3,4": "magic_archer",
        "2,2": "archer_queen",
      },
      onnx_board: [
        { name: "knight", star: 3, row: 0, col: 1, conf: 0.97 },
        { name: "valkyrie", star: 2, row: 0, col: 3, conf: 0.93 },
        { name: "dark_prince", star: 2, row: 1, col: 2, conf: 0.91 },
        { name: "musketeer", star: 3, row: 3, col: 0, conf: 0.98 },
        { name: "magic_archer", star: 2, row: 3, col: 4, conf: 0.95 },
        { name: "archer_queen", star: 2, row: 2, col: 2, conf: 0.94 },
      ],
    },
  ],
};

export async function apiListAutopsyMatches(limit = 30): Promise<AutopsyMatchSummary[]> {
  if (!isTauriRuntime()) return MOCK_AUTOPSY_MATCHES;
  return invoke<AutopsyMatchSummary[]>("list_autopsy_matches", { limit });
}

export async function apiGetAutopsyMatch(matchId: string): Promise<AutopsyMatchDetail> {
  if (!isTauriRuntime()) {
    return { ...MOCK_AUTOPSY_DETAIL, match_id: matchId };
  }
  return invoke<AutopsyMatchDetail>("get_autopsy_match", { matchId });
}

export async function apiReadFlightFrame(matchId: string, filename: string): Promise<string> {
  if (!isTauriRuntime()) {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="360" height="640" viewBox="0 0 360 640">
      <defs><linearGradient id="bg" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="#131922"/><stop offset="100%" stop-color="#0b0f14"/></linearGradient></defs>
      <rect width="360" height="640" fill="url(#bg)"/>
      <rect x="24" y="96" width="312" height="340" rx="18" fill="#182230" stroke="#32ADE6" stroke-opacity="0.35"/>
      <text x="180" y="54" fill="#F5F7FA" font-family="Segoe UI" font-size="14" font-weight="700" text-anchor="middle">${filename}</text>
      <text x="180" y="76" fill="#8D96A3" font-family="monospace" font-size="11" text-anchor="middle">${matchId}</text>
      <text x="180" y="272" fill="#32ADE6" font-family="Segoe UI" font-size="13" font-weight="600" text-anchor="middle">Capture FlightRecorder 900×1600</text>
      <text x="180" y="294" fill="#8D96A3" font-family="Segoe UI" font-size="11" text-anchor="middle">Calques SVG actifs par-dessus</text>
    </svg>`;
    return `data:image/svg+xml;charset=utf-8,${encodeURIComponent(svg)}`;
  }
  return invoke<string>("read_flight_frame", { matchId, filename });
}

export async function apiOpenLogsFolder(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_logs_folder");
}

export async function apiGetLabLostRounds(limit = 15): Promise<LostRoundSummary[]> {
  if (!isTauriRuntime()) {
    return [
      {
        id: "20261226_171903_9991e0:R4",
        match_id: "20261226_171903_9991e0",
        round: 4,
        ts: "2026-12-26 17:22:12",
        ruler: "royale_king",
        modifier: "bebida_monstruosa",
        modifier_label: "Boisson Monstrueuse",
        our_count: 5,
        enemy_count: 5,
        enemy_source: "scout_intel",
        has_enemy_board: true,
      },
    ];
  }
  const res = await invoke<{ rounds?: LostRoundSummary[] }>("get_lab_lost_rounds", { limit });
  return res.rounds || [];
}

export async function apiAnalyzeLabRound(
  matchId?: string,
  round?: number,
  seeds = 100
): Promise<LostRoundAnalysis> {
  if (!isTauriRuntime()) {
    const enemySpec: LabTeam = {
      units: [
        { name: "dark_prince", star: 3, row: 0, col: 2 },
        { name: "mega_knight", star: 2, row: 0, col: 3 },
        { name: "knight", star: 1, row: 0, col: 1 },
        { name: "archer", star: 2, row: 1, col: 2 },
        { name: "dart_goblin", star: 2, row: 1, col: 3 },
      ],
      items: [],
      ruler: "royale_king",
      rounds_lost: 0,
      undead_kos: 0,
      num_dummies: 0,
    };
    const actualSpec: LabTeam = {
      units: [
        { name: "pekka", star: 2, row: 0, col: 1 },
        { name: "bandit", star: 1, row: 0, col: 2 },
        { name: "firecracker", star: 3, row: 3, col: 2 },
        { name: "spear_goblin", star: 2, row: 3, col: 0 },
        { name: "archer_queen", star: 1, row: 3, col: 4 },
      ],
      items: [["pekka_sword", 1]],
      ruler: "royale_king",
      rounds_lost: 2,
      undead_kos: 0,
      num_dummies: 0,
    };
    const optSpec: LabTeam = {
      units: [
        { name: "pekka", star: 2, row: 0, col: 0 },
        { name: "bandit", star: 1, row: 0, col: 2 },
        { name: "firecracker", star: 3, row: 3, col: 2 },
        { name: "spear_goblin", star: 2, row: 3, col: 4 },
        { name: "archer_queen", star: 1, row: 3, col: 0 },
      ],
      items: [["pekka_sword", 2]],
      ruler: "royale_king",
      rounds_lost: 2,
      undead_kos: 0,
      num_dummies: 0,
    };
    return {
      ok: true,
      round_info: {
        id: "20261226_171903_9991e0:R4",
        match_id: "20261226_171903_9991e0",
        round: 4,
        ts: "2026-12-26 17:22:12",
        ruler: "royale_king",
        modifier: "bebida_monstruosa",
        modifier_label: "Boisson Monstrueuse",
        our_count: 5,
        enemy_count: 5,
        enemy_source: "scout_intel",
        has_enemy_board: true,
      },
      enemy_spec: enemySpec,
      actual: { spec: actualSpec, metrics: { winrate: 38.0, avg_dmg_dealt: 1.4, avg_dmg_taken: 2.3 } },
      optimal: {
        spec: optSpec,
        metrics: { winrate: 76.0, avg_dmg_dealt: 3.1, avg_dmg_taken: 0.9 },
        strategy: "last_look(mirror_flip)",
      },
      delta_winrate: 38.0,
      recommendations: [
        "Équiper Épée de P.E.K.K.A sur Artificière 3★",
        "Déplacer P.E.K.K.A 2★ : (0,1) → (0,0) [ligne avant]",
        "Déplacer Gobelin à lance 2★ : (3,0) → (3,4) [ligne arrière]",
      ],
    };
  }
  return invoke<LostRoundAnalysis>("analyze_lab_round", { matchId, round, seeds });
}

export async function subscribeBotEvents(handlers: {
  onStatus: (s: BotStatusPayload) => void;
  onLog: (l: LogEntry) => void;
  onMatch: (m: MatchRecord) => void;
  onError: (msg: string) => void;
  onProgress?: (p: BotProgressPayload) => void;
  onObserve?: (obs: ObservePayload) => void;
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
  if (handlers.onObserve) {
    const cb = handlers.onObserve;
    unlisteners.push(await listen<ObservePayload>("bot:observe", (e) => cb(e.payload)));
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
