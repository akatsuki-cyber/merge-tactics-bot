use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter};

use crate::config_store::{
    clear_dirty_session, resolve_python_exe, validate_config, write_dirty_session, BotConfig,
    DirtySession,
};
use crate::stats_reader::parse_summary_line;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NEW_PROCESS_GROUP: u32 = 0x00000200;
#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum BotRunState {
    Stopped,
    Running,
    Paused,
    Error,
}

#[derive(Debug, Clone, Serialize)]
pub struct BotStatusPayload {
    pub state: BotRunState,
    pub pid: Option<u32>,
    pub started_at_ms: Option<u64>,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct BotProgressPayload {
    pub match_current: u32,
    pub match_total: u32,
    pub round: u32,
    pub phase: String,
    pub hp: Option<u32>,
}

#[derive(Debug, Clone, Serialize)]
pub struct LogEventPayload {
    pub id: u64,
    pub ts: String,
    pub level: String,
    pub tag: String,
    pub message: String,
}

pub struct BotRuntime {
    pub child: Option<Child>,
    pub status: BotStatusPayload,
    pub last_progress: Option<BotProgressPayload>,
    pub log_seq: u64,
    pub active_serial: Option<String>,
    pub prev_stayon: Option<String>,
    pub is_coach_mode: bool,
}

impl Default for BotRuntime {
    fn default() -> Self {
        Self {
            child: None,
            status: BotStatusPayload {
                state: BotRunState::Stopped,
                pid: None,
                started_at_ms: None,
                message: "Prêt".into(),
            },
            last_progress: None,
            log_seq: 0,
            active_serial: None,
            prev_stayon: None,
            is_coach_mode: false,
        }
    }
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn now_hms() -> String {
    let secs = (now_ms() / 1000) % 86_400;
    let h = (secs / 3600) % 24;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn adb_cmd(serial: Option<&str>) -> Command {
    let mut cmd = Command::new("adb");
    if let Some(s) = serial {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            cmd.args(["-s", trimmed]);
        }
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    cmd
}

pub fn resolve_active_serial(preferred: Option<&str>) -> Option<String> {
    if let Some(p) = preferred {
        let trimmed = p.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    let out = adb_cmd(None).arg("devices").output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    for line in text.lines().skip(1) {
        let mut parts = line.split_whitespace();
        if let (Some(serial), Some("device")) = (parts.next(), parts.next()) {
            return Some(serial.to_string());
        }
    }
    None
}

pub fn query_stayon(serial: Option<&str>) -> Option<String> {
    let out = adb_cmd(serial)
        .args(["shell", "settings", "get", "global", "stay_on_while_plugged_in"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let val = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !val.is_empty() && val.chars().all(|c| c.is_ascii_digit()) {
        Some(val)
    } else {
        None
    }
}

pub fn restore_device_state(
    preferred_serial: Option<&str>,
    prev_stayon: Option<&str>,
) -> Result<String, String> {
    let resolved = resolve_active_serial(preferred_serial);
    let target = resolved.as_deref();

    let out = adb_cmd(target)
        .args(["shell", "wm", "size", "reset"])
        .output()
        .map_err(|e| format!("Impossible d'exécuter adb : {e}"))?;

    // Always restore stay_on_while_plugged_in to prevent OLED burn-in after forced kills
    if let Some(prev) = prev_stayon {
        let _ = adb_cmd(target)
            .args([
                "shell",
                "settings",
                "put",
                "global",
                "stay_on_while_plugged_in",
                prev,
            ])
            .output();
    } else {
        let _ = adb_cmd(target)
            .args(["shell", "svc", "power", "stayon", "false"])
            .output();
    }

    if out.status.success() {
        match target {
            Some(s) => Ok(format!(
                "Résolution et veille écran restaurées ({s})."
            )),
            None => Ok("Résolution et veille écran restaurées (wm size reset).".to_string()),
        }
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        Err(format!("Échec wm size reset : {}", err.trim()))
    }
}

fn classify_log_line(raw: &str) -> (String, String, String) {
    let level = if raw.contains("ERROR") || raw.contains("Traceback") || raw.contains("FAILED") {
        "ERROR"
    } else if raw.contains("WARNING") || raw.contains("[NET]") || raw.contains("[WATCHDOG]") {
        "WARN"
    } else if raw.contains("DEBUG") {
        "DEBUG"
    } else {
        "INFO"
    };

    let tag = if let Some(s) = raw.find('[') {
        if let Some(e) = raw[s + 1..].find(']') {
            raw[s + 1..s + 1 + e].to_string()
        } else {
            "BOT".to_string()
        }
    } else {
        "BOT".to_string()
    };

    (level.to_string(), tag, raw.to_string())
}

fn parse_progress_line(line: &str) -> Option<BotProgressPayload> {
    let idx = line.find("[PROGRESS]")?;
    let rest = &line[idx + "[PROGRESS]".len()..];
    let mut match_current = 0u32;
    let mut match_total = 0u32;
    let mut round = 0u32;
    let mut phase = "lobby".to_string();
    let mut hp: Option<u32> = None;

    for tok in rest.split_whitespace() {
        if let Some(v) = tok.strip_prefix("match=") {
            if let Some((a, b)) = v.split_once('/') {
                match_current = a.parse().unwrap_or(0);
                match_total = b.parse().unwrap_or(0);
            }
        } else if let Some(v) = tok.strip_prefix("round=") {
            round = v.parse().unwrap_or(0);
        } else if let Some(v) = tok.strip_prefix("phase=") {
            phase = v.to_string();
        } else if let Some(v) = tok.strip_prefix("hp=") {
            hp = v.parse().ok();
        }
    }

    Some(BotProgressPayload {
        match_current,
        match_total,
        round,
        phase,
        hp,
    })
}

/// Unified stream parser for BOTH stdout and stderr (guarantees [PROGRESS] and [SUMMARY]
/// are always parsed regardless of Python StreamHandler configuration).
fn handle_stream_line(app: &AppHandle, rt_c: &Arc<Mutex<BotRuntime>>, line: &str) {
    let (level, tag, msg) = classify_log_line(line);
    let seq = {
        if let Ok(mut rt) = rt_c.lock() {
            rt.log_seq += 1;
            rt.log_seq
        } else {
            0
        }
    };
    let ev = LogEventPayload {
        id: seq,
        ts: now_hms(),
        level: level.clone(),
        tag,
        message: msg.clone(),
    };
    let _ = app.emit("bot:log", &ev);
    if line.contains("[PROGRESS]") {
        if let Some(prog) = parse_progress_line(line) {
            if let Ok(mut rt) = rt_c.lock() {
                rt.last_progress = Some(prog.clone());
            }
            let _ = app.emit("bot:progress", &prog);
        }
    }
    if line.contains("[OBSERVE_JSON]") {
        if let Some(idx) = line.find("[OBSERVE_JSON]") {
            let raw_json = line[idx + "[OBSERVE_JSON]".len()..].trim();
            if let Ok(val) = serde_json::from_str::<serde_json::Value>(raw_json) {
                let _ = app.emit("bot:observe", &val);
            }
        }
    }
    if line.contains("[SUMMARY]") {
        if let Some(rec) = parse_summary_line(line, seq as usize) {
            let _ = app.emit("bot:match_summary", &rec);
        }
    }
    if level == "ERROR" {
        let _ = app.emit("bot:error", &msg);
    }
}

pub fn cleanup_control_flags(bot_root: &Path) {
    let logs = bot_root.join("logs");
    let _ = fs::remove_file(logs.join(".pause"));
    let _ = fs::remove_file(logs.join(".stop"));
}

pub fn spawn_bot(
    app: AppHandle,
    runtime_arc: Arc<Mutex<BotRuntime>>,
    app_config_dir: PathBuf,
    cfg: &BotConfig,
) -> Result<BotStatusPayload, String> {
    validate_config(cfg)?;

    let bot_root = Path::new(&cfg.bot_root);
    let script = if cfg.overnight_mode {
        bot_root.join("utils").join("overnight_runner.py")
    } else {
        bot_root.join("run_tablet.py")
    };
    if !script.is_file() {
        return Err(format!("{} introuvable dans {}", script.display(), bot_root.display()));
    }

    {
        let rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        if rt.child.is_some()
            && matches!(rt.status.state, BotRunState::Running | BotRunState::Paused)
        {
            return Err("Le bot est déjà en cours d'exécution.".into());
        }
    }

    cleanup_control_flags(bot_root);

    let active_serial = resolve_active_serial(cfg.adb_serial.as_deref());
    let prev_stayon = query_stayon(active_serial.as_deref());
    let started_at = now_ms();

    let py = resolve_python_exe(bot_root);
    let mut cmd = Command::new(&py);
    cmd.current_dir(bot_root)
        .env("PYTHONUNBUFFERED", "1")
        .arg("-u")
        .arg(&script)
        .arg("--planner")
        .arg(&cfg.planner)
        .arg("--transport")
        .arg(&cfg.transport)
        .arg("--ruler")
        .arg(&cfg.ruler)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if let Some(ref serial) = active_serial {
        cmd.env("ADB_SERIAL", serial);
    }
    if cfg.overnight_mode {
        cmd.arg("--min-battery")
            .arg(cfg.min_battery.to_string())
            .arg("--max-hours")
            .arg(format!("{:.1}", cfg.max_hours))
            .arg("--max-temp")
            .arg(format!("{:.1}", cfg.max_temp_c as f32));
        if !cfg.collect_dataset {
            cmd.arg("--no-collect");
        }
    } else {
        if cfg.default_matches > 0 {
            cmd.arg("--matches").arg(cfg.default_matches.to_string());
        }
        if cfg.collect_dataset {
            cmd.arg("--collect-dataset");
        }
    }
    if !cfg.auto_search {
        cmd.arg("--no-search");
    }
    if !cfg.record_flight {
        cmd.arg("--no-record");
    }

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Impossible de lancer {} : {e}", py.display()))?;
    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    write_dirty_session(
        &app_config_dir,
        &DirtySession {
            serial: active_serial.clone(),
            prev_stayon: prev_stayon.clone(),
            started_at_ms: started_at,
        },
    );

    let mode_label = if cfg.overnight_mode {
        format!("Nuit (≥{}% · ≤{}°C)", cfg.min_battery, cfg.max_temp_c)
    } else {
        format!("{} / {}", cfg.planner, cfg.transport)
    };
    let status = BotStatusPayload {
        state: BotRunState::Running,
        pid: Some(pid),
        started_at_ms: Some(started_at),
        message: format!("Actif (PID {pid}) · {mode_label}"),
    };

    {
        let mut rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        rt.child = Some(child);
        rt.status = status.clone();
        rt.active_serial = active_serial.clone();
        rt.prev_stayon = prev_stayon.clone();
        rt.is_coach_mode = false;
    }
    let _ = app.emit("bot:status", &status);
    let _ = app.emit(
        "bot:progress",
        &BotProgressPayload {
            match_current: 0,
            match_total: cfg.default_matches,
            round: 0,
            phase: "starting".into(),
            hp: None,
        },
    );

    if let Some(out_stream) = stdout {
        let app_c = app.clone();
        let rt_c = runtime_arc.clone();
        thread::spawn(move || {
            let reader = BufReader::new(out_stream);
            for line in reader.lines().map_while(Result::ok) {
                handle_stream_line(&app_c, &rt_c, &line);
            }
        });
    }

    if let Some(err_stream) = stderr {
        let app_c = app.clone();
        let rt_c = runtime_arc.clone();
        thread::spawn(move || {
            let reader = BufReader::new(err_stream);
            for line in reader.lines().map_while(Result::ok) {
                handle_stream_line(&app_c, &rt_c, &line);
            }
        });
    }

    // Monitor process exit
    let app_w = app.clone();
    let rt_w = runtime_arc.clone();
    let bot_root_owned = bot_root.to_path_buf();
    let cfg_dir_owned = app_config_dir;
    thread::spawn(move || loop {
        thread::sleep(Duration::from_millis(400));
        let exited: Option<(Option<i32>, Option<String>, Option<String>)> = {
            let mut rt = match rt_w.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            if let Some(ref mut ch) = rt.child {
                match ch.try_wait() {
                    Ok(Some(st)) => {
                        rt.child = None;
                        Some((st.code(), rt.active_serial.clone(), rt.prev_stayon.clone()))
                    }
                    Ok(None) => None,
                    Err(_) => {
                        rt.child = None;
                        Some((Some(-1), rt.active_serial.clone(), rt.prev_stayon.clone()))
                    }
                }
            } else {
                return;
            }
        };
        if let Some((code, serial, stayon)) = exited {
            cleanup_control_flags(&bot_root_owned);
            clear_dirty_session(&cfg_dir_owned);
            let final_status = if code == Some(0) {
                BotStatusPayload {
                    state: BotRunState::Stopped,
                    pid: None,
                    started_at_ms: None,
                    message: "Session terminée proprement (résolution restaurée)".into(),
                }
            } else {
                let _ = restore_device_state(serial.as_deref(), stayon.as_deref());
                let msg = format!("Processus interrompu (code={code:?}) · écran restauré");
                let _ = app_w.emit("bot:error", &msg);
                BotStatusPayload {
                    state: BotRunState::Error,
                    pid: None,
                    started_at_ms: None,
                    message: msg,
                }
            };
            if let Ok(mut rt) = rt_w.lock() {
                rt.status = final_status.clone();
                rt.active_serial = None;
                rt.prev_stayon = None;
                rt.is_coach_mode = false;
            }
            let _ = app_w.emit("bot:status", &final_status);
            return;
        }
    });

    Ok(status)
}

/// Launch 100% read-only AI Live Coach (`bot.py --observe`, ZERO taps, ZERO `wm size` override).
pub fn spawn_coach_mode(
    app: AppHandle,
    runtime_arc: Arc<Mutex<BotRuntime>>,
    cfg: &BotConfig,
) -> Result<BotStatusPayload, String> {
    validate_config(cfg)?;

    let bot_root = Path::new(&cfg.bot_root);
    let script = bot_root.join("bot.py");
    if !script.is_file() {
        return Err(format!(
            "{} introuvable dans {}",
            script.display(),
            bot_root.display()
        ));
    }

    {
        let rt = runtime_arc
            .lock()
            .map_err(|_| "Verrou runtime corrompu".to_string())?;
        if rt.child.is_some()
            && matches!(rt.status.state, BotRunState::Running | BotRunState::Paused)
        {
            return Err("Une session bot ou coach est déjà active.".into());
        }
    }

    cleanup_control_flags(bot_root);
    let active_serial = resolve_active_serial(cfg.adb_serial.as_deref());
    let started_at = now_ms();

    let py = resolve_python_exe(bot_root);
    let mut cmd = Command::new(&py);
    cmd.current_dir(bot_root)
        .env("PYTHONUNBUFFERED", "1")
        .arg("-u")
        .arg(&script)
        .arg("--observe")
        .arg("--planner")
        .arg(&cfg.planner)
        .arg("--transport")
        .arg(&cfg.transport)
        .arg("--ruler")
        .arg(&cfg.ruler)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    if let Some(ref serial) = active_serial {
        cmd.env("ADB_SERIAL", serial);
    }

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Impossible de lancer le Coach Live : {e}"))?;
    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let status = BotStatusPayload {
        state: BotRunState::Running,
        pid: Some(pid),
        started_at_ms: Some(started_at),
        message: format!("Coach Live 0-clic actif (PID {pid}) · 0 tap, résolution native"),
    };

    {
        let mut rt = runtime_arc
            .lock()
            .map_err(|_| "Verrou runtime corrompu".to_string())?;
        rt.child = Some(child);
        rt.status = status.clone();
        rt.active_serial = active_serial;
        rt.prev_stayon = None;
        rt.is_coach_mode = true;
    }
    let _ = app.emit("bot:status", &status);

    if let Some(out_stream) = stdout {
        let app_c = app.clone();
        let rt_c = runtime_arc.clone();
        thread::spawn(move || {
            let reader = BufReader::new(out_stream);
            for line in reader.lines().map_while(Result::ok) {
                handle_stream_line(&app_c, &rt_c, &line);
            }
        });
    }
    if let Some(err_stream) = stderr {
        let app_c = app.clone();
        let rt_c = runtime_arc.clone();
        thread::spawn(move || {
            let reader = BufReader::new(err_stream);
            for line in reader.lines().map_while(Result::ok) {
                handle_stream_line(&app_c, &rt_c, &line);
            }
        });
    }

    let app_w = app.clone();
    let rt_w = runtime_arc.clone();
    let bot_root_owned = bot_root.to_path_buf();
    thread::spawn(move || loop {
        thread::sleep(Duration::from_millis(400));
        let exited = {
            let mut rt = match rt_w.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            if let Some(ref mut ch) = rt.child {
                match ch.try_wait() {
                    Ok(Some(st)) => {
                        rt.child = None;
                        Some(st.code())
                    }
                    Ok(None) => None,
                    Err(_) => {
                        rt.child = None;
                        Some(Some(-1))
                    }
                }
            } else {
                return;
            }
        };
        if let Some(code) = exited {
            cleanup_control_flags(&bot_root_owned);
            let final_status = BotStatusPayload {
                state: if code == Some(0) {
                    BotRunState::Stopped
                } else {
                    BotRunState::Error
                },
                pid: None,
                started_at_ms: None,
                message: if code == Some(0) {
                    "Coach Live arrêté proprement".into()
                } else {
                    format!("Coach Live interrompu (code={code:?})")
                },
            };
            if let Ok(mut rt) = rt_w.lock() {
                rt.status = final_status.clone();
                rt.active_serial = None;
                rt.prev_stayon = None;
                rt.is_coach_mode = false;
            }
            let _ = app_w.emit("bot:status", &final_status);
            return;
        }
    });

    Ok(status)
}

pub fn stop_bot(
    app: &AppHandle,
    runtime_arc: &Arc<Mutex<BotRuntime>>,
    bot_root: &Path,
    app_config_dir: &Path,
) -> Result<BotStatusPayload, String> {
    let logs = bot_root.join("logs");
    let _ = fs::create_dir_all(&logs);
    let _ = fs::remove_file(logs.join(".pause"));
    let _ = fs::write(logs.join(".stop"), "stop");

    let mut graceful_pid: Option<u32> = None;
    let mut exited_cleanly = false;
    for _ in 0..35 {
        let check = {
            let mut rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
            if let Some(ref mut ch) = rt.child {
                graceful_pid = Some(ch.id());
                match ch.try_wait() {
                    Ok(Some(_)) => {
                        rt.child = None;
                        Some(true)
                    }
                    Ok(None) => Some(false),
                    Err(_) => {
                        rt.child = None;
                        Some(true)
                    }
                }
            } else {
                None
            }
        };
        match check {
            None | Some(true) => {
                exited_cleanly = true;
                break;
            }
            Some(false) => {
                thread::sleep(Duration::from_millis(100));
            }
        }
    }

    let (serial, prev_stayon, was_coach) = {
        let rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        (
            rt.active_serial.clone(),
            rt.prev_stayon.clone(),
            rt.is_coach_mode,
        )
    };

    let mut forced = false;
    if !exited_cleanly {
        let mut rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        if let Some(ref mut ch) = rt.child {
            let pid = ch.id();
            graceful_pid = Some(pid);
            forced = true;
            #[cfg(target_os = "windows")]
            {
                let mut killer = Command::new("taskkill");
                killer
                    .args(["/PID", &pid.to_string(), "/T", "/F"])
                    .creation_flags(CREATE_NO_WINDOW);
                let _ = killer.status();
            }
            let _ = ch.kill();
            let _ = ch.wait();
            rt.child = None;
        }
    }

    cleanup_control_flags(bot_root);
    clear_dirty_session(app_config_dir);
    if forced && !was_coach {
        let _ = restore_device_state(serial.as_deref(), prev_stayon.as_deref());
    }

    let status = BotStatusPayload {
        state: BotRunState::Stopped,
        pid: None,
        started_at_ms: None,
        message: if was_coach {
            "Coach Live arrêté".into()
        } else {
            match (graceful_pid, forced) {
                (Some(p), false) => format!("Bot arrêté proprement (PID {p}) · résolution restaurée"),
                (Some(p), true) => format!("Bot arrêté (PID {p}) · résolution et veille restaurées"),
                (None, _) => "Déjà arrêté".into(),
            }
        },
    };
    if let Ok(mut rt) = runtime_arc.lock() {
        rt.status = status.clone();
        rt.active_serial = None;
        rt.prev_stayon = None;
        rt.is_coach_mode = false;
    }
    let _ = app.emit("bot:status", &status);
    Ok(status)
}
