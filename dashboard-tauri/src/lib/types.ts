export type BotRunState = "stopped" | "running" | "paused" | "error";

export type NavTab = "overview" | "console" | "history" | "settings";

export type LogLevel = "INFO" | "WARN" | "ERROR" | "DEBUG";

export interface BotStatusPayload {
  state: BotRunState;
  pid: number | null;
  started_at_ms: number | null;
  message: string;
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

export interface BotConfig {
  bot_root: string;
  planner: "expectimax" | "search" | "greedy";
  transport: "auto" | "scrcpy" | "adb";
  ruler: "royale_king";
  default_matches: number;
  record_flight: boolean;
  auto_search: boolean;
  collect_dataset: boolean;
  start_minimized: boolean;
  notify_on_error: boolean;
  high_contrast: boolean;
  dev_mode: boolean;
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
