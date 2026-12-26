import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AuditReport,
  AuthVerifyResult,
  BotConfig,
  BotProgressPayload,
  BotStatusPayload,
  BugRegistryPayload,
  BugStatus,
  DevAuthStatus,
  LabAnalysisResult,
  LabLostRoundSummary,
  LabSimMetrics,
  LabTeamSpec,
  LogEntry,
  MatchRecord,
  NewBugInput,
  PrereqItem,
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
};

export const MOCK_PREREQS: PrereqItem[] = [
  { id: "python", label: "Python (.venv)", ok: true, optional: false, detail: "Environnement .venv détecté" },
  { id: "script", label: "Script bot", ok: true, optional: false, detail: "run_tablet.py présent" },
  { id: "adb", label: "ADB / Tablette USB", ok: true, optional: false, detail: "Connecté : d5d42253 (aperçu mock)" },
  { id: "scrcpy", label: "scrcpy (flux H.264)", ok: true, optional: true, detail: "Actif (contrôle binaire rapide)" },
  { id: "models", label: "Modèles IA (ONNX + Surrogate)", ok: true, optional: true, detail: "Surrogate: OK · Crop: OK · YOLO: OK" },
];

export const MOCK_HISTORY: MatchRecord[] = [
  {
    id: "mock-5",
    timestamp: "12-26 17:19",
    place: 1,
    trophies: 16,
    modifier: "negocios_fructiferos",
    round: "R6",
    duration_s: 309,
    stars_2plus: 5,
    stars_3: 2,
    synergies: ["ace(2)", "noble(2)", "ranger(2)", "tank(2)"],
  },
  {
    id: "mock-4",
    timestamp: "12-26 17:12",
    place: 2,
    trophies: 12,
    modifier: "invita_la_casa",
    round: "R6",
    duration_s: 295,
    stars_2plus: 8,
    stars_3: 3,
    synergies: ["ranger(4)", "noble(2)", "forest(2)", "tank(2)"],
  },
  {
    id: "mock-3",
    timestamp: "12-26 17:04",
    place: 3,
    trophies: -1,
    modifier: "bebida_monstruosa",
    round: "R4",
    duration_s: 189,
    stars_2plus: 4,
    stars_3: 1,
    synergies: ["ace(2)", "assassin(2)", "forest(2)", "superstar(2)"],
  },
  {
    id: "mock-2",
    timestamp: "12-26 16:51",
    place: 1,
    trophies: 18,
    modifier: "el_banco_de_pandora",
    round: "R7",
    duration_s: 342,
    stars_2plus: 9,
    stars_3: 4,
    synergies: ["forest(4)", "ranger(2)", "noble(2)"],
  },
  {
    id: "mock-1",
    timestamp: "12-26 16:40",
    place: 2,
    trophies: 10,
    modifier: "ultimo_esfuerzo",
    round: "R5",
    duration_s: 245,
    stars_2plus: 6,
    stars_3: 2,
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

export async function apiGetBotProgress(): Promise<BotProgressPayload | null> {
  if (!isTauriRuntime()) return null;
  return invoke<BotProgressPayload | null>("get_bot_progress");
}

export async function apiGetLabLostRounds(limit = 15): Promise<LabLostRoundSummary[]> {
  if (!isTauriRuntime()) {
    return [
      {
        id: "mock:R4",
        match_id: "mock",
        round: 4,
        ts: "2026-12-26 17:22",
        ruler: "royale_king",
        modifier: "bebida_monstruosa",
        modifier_label: "Bebida monstruosa",
        our_count: 5,
        enemy_count: 5,
        enemy_source: "scout_intel",
        has_enemy_board: true,
      },
    ];
  }
  const res = await invoke<{ rounds?: LabLostRoundSummary[] }>("get_lab_lost_rounds", { limit });
  return res.rounds || [];
}

export async function apiAnalyzeLabRound(
  matchId?: string,
  round?: number,
  seeds = 100
): Promise<LabAnalysisResult> {
  if (!isTauriRuntime()) {
    const enemySpec: LabTeamSpec = {
      units: [
        { name: "dark_prince", star: 3, row: 0, col: 2 },
        { name: "mega_knight", star: 2, row: 0, col: 3 },
        { name: "knight", star: 1, row: 0, col: 1 },
        { name: "archer", star: 2, row: 1, col: 2 },
        { name: "dart_goblin", star: 2, row: 1, col: 3 },
      ],
      items: [],
    };
    const actualSpec: LabTeamSpec = {
      units: [
        { name: "pekka", star: 2, row: 0, col: 1 },
        { name: "bandit", star: 1, row: 0, col: 2 },
        { name: "firecracker", star: 3, row: 3, col: 2 },
        { name: "spear_goblin", star: 2, row: 3, col: 0 },
        { name: "archer_queen", star: 1, row: 3, col: 4 },
      ],
      items: [["equipment_sword", 1]],
    };
    const optSpec: LabTeamSpec = {
      units: [
        { name: "pekka", star: 2, row: 0, col: 0 },
        { name: "bandit", star: 1, row: 0, col: 2 },
        { name: "firecracker", star: 3, row: 3, col: 2 },
        { name: "spear_goblin", star: 2, row: 3, col: 4 },
        { name: "archer_queen", star: 1, row: 3, col: 0 },
      ],
      items: [["equipment_sword", 2]],
    };
    return {
      ok: true,
      round_info: {
        id: "mock:R4",
        match_id: "mock",
        round: 4,
        ts: "2026-12-26 17:22",
        ruler: "royale_king",
        modifier: "bebida_monstruosa",
        modifier_label: "Bebida monstruosa",
        our_count: 5,
        enemy_count: 5,
        enemy_source: "scout_intel",
        has_enemy_board: true,
      },
      enemy_spec: enemySpec,
      actual: {
        spec: actualSpec,
        metrics: { backend: "rust", seeds: 100, winrate: 38.0, wins: 38, draws: 0, losses: 62, avg_dmg_dealt: 1.4, avg_dmg_taken: 2.3, avg_duration_s: 10.4, avg_score: -18.2 },
      },
      optimal: {
        spec: optSpec,
        metrics: { backend: "rust", seeds: 100, winrate: 76.0, wins: 76, draws: 0, losses: 24, avg_dmg_dealt: 3.1, avg_dmg_taken: 0.9, avg_duration_s: 8.5, avg_score: 64.5 },
        strategy: "last_look(mirror_flip)",
      },
      delta_winrate: 38.0,
      recommendations: [
        "Équiper Épée de P.E.K.K.A sur Artificière 3★",
        "Déplacer P.E.K.K.A 2★ : (0,1) → (0,0) [ligne avant]",
      ],
    };
  }
  return invoke<LabAnalysisResult>("analyze_lab_round", { matchId, round, seeds });
}

export async function apiSimulateLabCustom(payload: {
  our_spec: LabTeamSpec;
  enemy_spec: LabTeamSpec;
  modifier: string;
  seeds: number;
}): Promise<{ ok: boolean; metrics?: LabSimMetrics }> {
  if (!isTauriRuntime()) {
    return {
      ok: true,
      metrics: { backend: "rust", seeds: payload.seeds, winrate: 64.0, wins: 64, draws: 0, losses: 36, avg_dmg_dealt: 2.7, avg_dmg_taken: 1.1, avg_duration_s: 9.2, avg_score: 41.0 },
    };
  }
  return invoke<{ ok: boolean; metrics?: LabSimMetrics }>("simulate_lab_custom", {
    payloadJson: JSON.stringify(payload),
  });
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

export async function apiGetMatchHistory(limit = 30): Promise<MatchRecord[]> {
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
  return () => {
    for (const u of unlisteners) u();
  };
}
