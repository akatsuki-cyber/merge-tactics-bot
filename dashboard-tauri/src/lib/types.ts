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

export type PlayerTab = "pilot" | "lab" | "autopsy";

export interface LabUnit {
  name: string;
  star: number;
  row: number;
  col: number;
}

export interface LabTeam {
  units: LabUnit[];
  items: Array<[string, number]>;
  ruler: string;
  rounds_lost: number;
  undead_kos?: number;
  num_dummies?: number;
}

export interface CombatLabRequest {
  team_a: LabTeam;
  team_b: LabTeam;
  modifier: string;
  trials: number;
  base_seed?: number;
}

export interface CombatLabResult {
  trials: number;
  wins_a: number;
  wins_b: number;
  draws: number;
  win_rate_a: number;
  avg_hp_delta: number;
  avg_damage_to_a: number;
  avg_damage_to_b: number;
  avg_survivors_a: number;
  avg_survivors_b: number;
  avg_goblin_elixir_a: number;
  avg_duration_s: number;
  dmg_bins: number[];
  elapsed_ms: number;
}

export interface PlacementOptimizeResult {
  baseline_win_rate: number;
  best_win_rate: number;
  delta_win_rate: number;
  best_units: LabUnit[];
  evaluated_layouts: number;
  elapsed_ms: number;
  summary: string;
}

export interface AutopsyMatchSummary {
  match_id: string;
  timestamp: string;
  modifier: string;
  ruler: string;
  final_place: number | null;
  rounds_count: number;
  hp_end: number | null;
  has_flight_frames: boolean;
  frame_count: number;
  anomaly_total: number;
}

export interface AutopsyDecisionStep {
  elixir: number;
  choice: string | null;
  tag: string;
  shop: Array<[string, number, boolean]>;
}

export interface AutopsyRoundRecord {
  round: number;
  ts: string;
  modifier: string;
  ruler: string;
  hp_start: number | null;
  hp_end: number | null;
  hp_delta: number | null;
  result: string;
  elixir_peak: number | null;
  elixir_end: number | null;
  all_hps: number[];
  active_synergies: string[];
  buys: string[];
  sells: string[];
  rewards_taken: string[];
  copies: Record<string, number>;
  board_map: Record<string, string>;
  scout_intel: Record<string, unknown> | null;
  decision_trace: AutopsyDecisionStep[];
}

export interface FlightFrameMeta {
  filename: string;
  round: number;
  tag: string;
  elixir: number | null;
  note: string;
  board_map: Record<string, string>;
  onnx_board: Array<{
    name?: string;
    star?: number;
    row?: number;
    col?: number;
    conf?: number;
  }>;
}

export interface AutopsyMatchDetail {
  match_id: string;
  modifier: string;
  ruler: string;
  final_place: number | null;
  summary_line: string;
  anomaly_counts: Record<string, number>;
  rounds: AutopsyRoundRecord[];
  frames: FlightFrameMeta[];
}

export interface ObserveShopCard {
  name: string;
  cost: number;
  is_merge: boolean;
  recommended: boolean;
}

export interface ObservePayload {
  phase: string;
  round: number;
  hp: number | null;
  all_hps: number[];
  elixir: number | null;
  ruler: string;
  recommendation: string;
  rec_action: "buy" | "hold" | "wait";
  rec_unit: string | null;
  rec_tag: string;
  placement_tip: string | null;
  expected_trophies: number | null;
  shop: ObserveShopCard[];
  board_units: Array<{ name: string; star: number; row?: number; col?: number }>;
  bench_count: number;
  board_count: number;
}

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
  trophies?: number | null;
  modifier: string;
  round: string;
  duration_s: number;
  stars_2plus: number;
  stars_3: number;
  synergies: string[];
}

export interface LostRoundSummary {
  id: string;
  match_id: string;
  round: number;
  ts: string;
  ruler: string;
  modifier: string;
  modifier_label: string;
  our_count: number;
  enemy_count: number;
  enemy_source: string;
  has_enemy_board: boolean;
}

export interface LostRoundAnalysis {
  ok: boolean;
  error?: string;
  round_info?: LostRoundSummary;
  enemy_spec?: LabTeam;
  actual?: { spec: LabTeam; metrics: { winrate: number; avg_dmg_dealt: number; avg_dmg_taken: number } };
  optimal?: { spec: LabTeam; metrics: { winrate: number; avg_dmg_dealt: number; avg_dmg_taken: number }; strategy: string };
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
