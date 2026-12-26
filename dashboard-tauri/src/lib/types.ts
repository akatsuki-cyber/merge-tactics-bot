export type BotRunState = "stopped" | "running" | "paused" | "error";

export type BusyAction = "start" | "stop" | "pause" | "resume" | "audit" | "reset" | null;

export type NavTab = "overview" | "console" | "history" | "lab" | "bugs" | "settings";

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

export interface MatchRecord {
  id: string;
  timestamp: string;
  place: number;
  trophies?: number | null;
  modifier: string;
  round: string;
  duration_s: number;
  stars_2plus: number;
  stars_3: number;
  synergies: string[];
}

export interface LabUnitSpec {
  name: string;
  star: number;
  row: number;
  col: number;
}

export interface LabTeamSpec {
  units: LabUnitSpec[];
  items: Array<[string, number] | string>;
  extra_traits?: Record<string, number>;
  ruler?: string;
  rounds_lost?: number;
  undead_kos?: number;
  num_dummies?: number;
}

export interface LabSimMetrics {
  backend: string;
  seeds: number;
  winrate: number;
  wins: number;
  draws: number;
  losses: number;
  avg_dmg_dealt: number;
  avg_dmg_taken: number;
  avg_duration_s: number;
  avg_score: number;
}

export interface LabLostRoundSummary {
  id: string;
  match_id: string;
  round: number;
  ts: string;
  ruler: string;
  modifier: string;
  modifier_label: string;
  hp_start?: number | null;
  hp_end?: number | null;
  hp_delta?: number | null;
  final_place?: number | null;
  our_count: number;
  enemy_count: number;
  enemy_source: string;
  has_enemy_board: boolean;
}

export interface LabAnalysisResult {
  ok: boolean;
  error?: string;
  round_info?: LabLostRoundSummary & {
    troop_labels?: Record<string, string>;
    item_labels?: Record<string, string>;
  };
  enemy_spec?: LabTeamSpec;
  actual?: { spec: LabTeamSpec; metrics: LabSimMetrics };
  optimal?: { spec: LabTeamSpec; metrics: LabSimMetrics; strategy: string };
  delta_winrate?: number;
  recommendations?: string[];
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
