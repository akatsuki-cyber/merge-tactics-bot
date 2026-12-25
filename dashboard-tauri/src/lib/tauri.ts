import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import type {
  AuditReport,
  BotConfig,
  BotStatusPayload,
  LogEntry,
  MatchRecord,
  PrereqItem,
} from "./types";

export function isTauriRuntime(): boolean {
  return typeof window !== "undefined" && "__TAURI_INTERNALS__" in window;
}

export const DEFAULT_CONFIG: BotConfig = {
  bot_root: "C:\\Users\\kojik\\.gemini\\antigravity\\scratch\\merge-tactics-bot",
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

export async function apiGetBotStatus(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return { state: "stopped", pid: null, started_at_ms: null, message: "Prêt (aperçu navigateur)" };
  }
  return invoke<BotStatusPayload>("get_bot_status");
}

export async function apiStartBot(config: BotConfig): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return {
      state: "running",
      pid: 4242,
      started_at_ms: Date.now(),
      message: `Actif (mock) · ${config.planner} / ${config.transport}`,
    };
  }
  return invoke<BotStatusPayload>("start_bot", { overrideConfig: config });
}

export async function apiStopBot(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return { state: "stopped", pid: null, started_at_ms: null, message: "Bot arrêté (mock)" };
  }
  return invoke<BotStatusPayload>("stop_bot");
}

export async function apiPauseBot(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return { state: "paused", pid: 4242, started_at_ms: Date.now(), message: "En pause (mock)" };
  }
  return invoke<BotStatusPayload>("pause_bot");
}

export async function apiResumeBot(): Promise<BotStatusPayload> {
  if (!isTauriRuntime()) {
    return { state: "running", pid: 4242, started_at_ms: Date.now(), message: "Actif · reprise (mock)" };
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

export async function apiOpenLogsFolder(): Promise<void> {
  if (!isTauriRuntime()) return;
  await invoke("open_logs_folder");
}

export async function subscribeBotEvents(handlers: {
  onStatus: (s: BotStatusPayload) => void;
  onLog: (l: LogEntry) => void;
  onMatch: (m: MatchRecord) => void;
  onError: (msg: string) => void;
}): Promise<() => void> {
  if (!isTauriRuntime()) return () => {};
  const unlisteners: UnlistenFn[] = [];
  unlisteners.push(await listen<BotStatusPayload>("bot:status", (e) => handlers.onStatus(e.payload)));
  unlisteners.push(await listen<LogEntry>("bot:log", (e) => handlers.onLog(e.payload)));
  unlisteners.push(await listen<MatchRecord>("bot:match_summary", (e) => handlers.onMatch(e.payload)));
  unlisteners.push(await listen<string>("bot:error", (e) => handlers.onError(e.payload)));
  return () => {
    for (const u of unlisteners) u();
  };
}
