use serde::{Deserialize, Serialize};
use std::fs;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter};

use crate::config_store::{resolve_python_exe, validate_config, BotConfig};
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
    pub log_seq: u64,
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
            log_seq: 0,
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

pub fn reset_tablet_resolution() -> Result<String, String> {
    let mut cmd = Command::new("adb");
    cmd.args(["shell", "wm", "size", "reset"]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd
        .output()
        .map_err(|e| format!("Impossible d'exécuter adb : {e}"))?;
    if out.status.success() {
        Ok("Résolution de la tablette réinitialisée (wm size reset).".to_string())
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        Err(format!("Échec wm size reset : {}", err.trim()))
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
    cfg: &BotConfig,
) -> Result<BotStatusPayload, String> {
    validate_config(cfg)?;

    let bot_root = Path::new(&cfg.bot_root);
    let script = bot_root.join("run_tablet.py");
    if !script.is_file() {
        return Err(format!("run_tablet.py introuvable dans {}", bot_root.display()));
    }

    {
        let rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        if rt.child.is_some()
            && matches!(rt.status.state, BotRunState::Running | BotRunState::Paused)
        {
            return Err("Le bot est déjà en cours d'exécution.".into());
        }
    }

    // Clear stale pause/stop flags before launching a fresh session
    cleanup_control_flags(bot_root);

    let py = resolve_python_exe(bot_root);
    let mut cmd = Command::new(&py);
    cmd.current_dir(bot_root)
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

    if cfg.default_matches > 0 {
        cmd.arg("--matches").arg(cfg.default_matches.to_string());
    }
    if !cfg.auto_search {
        cmd.arg("--no-search");
    }
    if !cfg.record_flight {
        cmd.arg("--no-record");
    }
    if cfg.collect_dataset {
        cmd.arg("--collect-dataset");
    }

    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NEW_PROCESS_GROUP | CREATE_NO_WINDOW);

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Impossible de lancer {} : {e}", py.display()))?;
    let pid = child.id();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    let status = BotStatusPayload {
        state: BotRunState::Running,
        pid: Some(pid),
        started_at_ms: Some(now_ms()),
        message: format!("Actif (PID {pid}) · {} / {}", cfg.planner, cfg.transport),
    };

    {
        let mut rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        rt.child = Some(child);
        rt.status = status.clone();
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

    // Stream stdout
    if let Some(out_stream) = stdout {
        let app_c = app.clone();
        let rt_c = runtime_arc.clone();
        thread::spawn(move || {
            let reader = BufReader::new(out_stream);
            for line in reader.lines().map_while(Result::ok) {
                let (level, tag, msg) = classify_log_line(&line);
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
                let _ = app_c.emit("bot:log", &ev);
                if line.contains("[PROGRESS]") {
                    if let Some(prog) = parse_progress_line(&line) {
                        let _ = app_c.emit("bot:progress", &prog);
                    }
                }
                if line.contains("[SUMMARY]") {
                    if let Some(rec) = parse_summary_line(&line, seq as usize) {
                        let _ = app_c.emit("bot:match_summary", &rec);
                    }
                }
                if level == "ERROR" {
                    let _ = app_c.emit("bot:error", &msg);
                }
            }
        });
    }

    // Stream stderr
    if let Some(err_stream) = stderr {
        let app_c = app.clone();
        let rt_c = runtime_arc.clone();
        thread::spawn(move || {
            let reader = BufReader::new(err_stream);
            for line in reader.lines().map_while(Result::ok) {
                let (level, tag, msg) = classify_log_line(&line);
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
                let _ = app_c.emit("bot:log", &ev);
                if level == "ERROR" {
                    let _ = app_c.emit("bot:error", &msg);
                }
            }
        });
    }

    // Monitor process exit
    let app_w = app.clone();
    let rt_w = runtime_arc.clone();
    let bot_root_owned = bot_root.to_path_buf();
    thread::spawn(move || loop {
        thread::sleep(Duration::from_millis(400));
        let exited: Option<Option<i32>> = {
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
            let final_status = if code == Some(0) {
                BotStatusPayload {
                    state: BotRunState::Stopped,
                    pid: None,
                    started_at_ms: None,
                    message: "Session terminée proprement (résolution restaurée)".into(),
                }
            } else {
                // Safety fallback: ensure tablet resolution is restored after an abnormal exit
                let _ = reset_tablet_resolution();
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
) -> Result<BotStatusPayload, String> {
    // 1. Signal cooperative graceful stop first (remove .pause so paused bot wakes immediately)
    let logs = bot_root.join("logs");
    let _ = fs::create_dir_all(&logs);
    let _ = fs::remove_file(logs.join(".pause"));
    let _ = fs::write(logs.join(".stop"), "stop");

    // 2. Wait up to 3.5s for run_tablet.py to exit cleanly and run its own restore_resolution()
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
            None => {
                exited_cleanly = true;
                break;
            }
            Some(true) => {
                exited_cleanly = true;
                break;
            }
            Some(false) => {
                thread::sleep(Duration::from_millis(100));
            }
        }
    }

    // 3. Hard kill fallback if still alive + guaranteed `adb shell wm size reset`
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
    if forced {
        let _ = reset_tablet_resolution();
    }

    let status = BotStatusPayload {
        state: BotRunState::Stopped,
        pid: None,
        started_at_ms: None,
        message: match (graceful_pid, forced) {
            (Some(p), false) => format!("Bot arrêté proprement (PID {p}) · résolution restaurée"),
            (Some(p), true) => format!("Bot arrêté (PID {p}) · résolution restaurée"),
            (None, _) => "Déjà arrêté".into(),
        },
    };
    if let Ok(mut rt) = runtime_arc.lock() {
        rt.status = status.clone();
    }
    let _ = app.emit("bot:status", &status);
    Ok(status)
}
