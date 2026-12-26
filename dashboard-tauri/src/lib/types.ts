export type BotRunState = "stopped" | "running" | "paused" | "error";

export type BusyAction =
  | "start"
  | "stop"
  | "pause"
  | "resume"
  | "audit"
  | "reset"
  | "support"
  | null;

export type NavTab = "overview" | "console" | "history" | "bugs" | "settings";

export type RulerId =
  | "royale_king"
  | "barbarian_king"
  | "spirit_empress"
  | "dagger_duchess"
  | "elixir_loong"
  | "goblin_queen"
  | "standard";

export type ThemeMode = "dark" | "light" | "system";

export type AppLanguage = "fr" | "en" | "es";

export interface SupportBundleResult {
  path: string;
  summary_text: string;
}

export type LogLevel = "INFO" | "WARN" | "ERROR" | "DEBUG";

export type BugStatus = "open" | "to_test" | "fixed";

export interface BotStatusPayload {
  state: BotRunState;
  pid: number | null;
  started_at_ms: number | null;
  message: string;
}

export interface BotProgressPayload {
  match_current: number;
  match_total: number;
  round: number;
  phase: string;
  hp: number | null;
}

export interface LogEntry {
  id: number;
  ts: string;
  level: LogLevel;
  tag: string;
  message: string;
}

export interface PrereqItem {
  id: string;
  label: string;
  ok: boolean;
  optional: boolean;
  detail: string;
}

export interface DeviceInfo {
  serial: string;
  state: string;
  model: string;
  is_emulator: boolean;
  battery_pct: number | null;
  temp_c: number | null;
}

export interface DirtySession {
  serial: string | null;
  prev_stayon: string | null;
  started_at_ms: number;
}

export interface MatchRecord {
  id: string;
  timestamp: string;
  place: number;
  modifier: string;
  round: string;
  duration_s: number;
  stars_2plus: number;
  stars_3: number;
  synergies: string[];
}

export interface BugEntry {
  id: string;
  category: "board" | "shop" | "vision" | "equip_net" | string;
  category_label: string;
  status: BugStatus;
  severity: "P0" | "P1" | "P2" | string;
  title: string;
  symptom: string;
  occurrences: number;
  last_seen: string;
  fix_summary: string;
  tech_ref: string;
}

export interface AuditSessionEntry {
  timestamp: string;
  label: string;
  result: string;
  notes: string;
}

export interface BugRegistryPayload {
  updated_at: string;
  bugs: BugEntry[];
  sessions: AuditSessionEntry[];
  synced_match_ids?: string[];
  source?: "live" | "embedded" | "mock" | string;
}

export interface NewBugInput {
  category: "board" | "shop" | "vision" | "equip_net";
  severity: "P0" | "P1" | "P2";
  title: string;
  symptom: string;
  tech_ref: string;
}

export interface AuthVerifyResult {
  ok: boolean;
  locked_secs: number;
  remaining_attempts: number;
  message: string;
}

export interface DevAuthStatus {
  unlocked: boolean;
  is_custom_password: boolean;
  locked_secs: number;
}

export interface BotConfig {
  bot_root: string;
  planner: "expectimax" | "search" | "greedy";
  transport: "auto" | "scrcpy" | "adb";
  ruler: RulerId;
  default_matches: number;
  record_flight: boolean;
  auto_search: boolean;
  collect_dataset: boolean;
  start_minimized: boolean;
  notify_on_error: boolean;
  high_contrast: boolean;
  dev_mode: boolean;
  adb_serial?: string | null;
  theme: ThemeMode;
  language: AppLanguage;
  overnight_mode: boolean;
  min_battery: number;
  max_hours: number;
  max_temp_c: number;
  minimize_to_tray: boolean;
  onboarding_done: boolean;
}

export interface AuditReport {
  kpis?: {
    matches_audited?: number;
    top1?: number;
    top2?: number;
    top1_rate?: number;
    top2_rate?: number;
    avg_place?: number | null;
    zero_tap_rate?: number | null;
    counts_by_severity?: Record<string, number>;
  };
  findings?: Array<{
    severity: string;
    code: string;
    match_id: string;
    round: number;
    detail: string;
  }>;
}
