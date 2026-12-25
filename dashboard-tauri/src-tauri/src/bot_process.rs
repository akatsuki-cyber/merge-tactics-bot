use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter};

use crate::config_store::{resolve_python_exe, BotConfig, validate_config};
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
        if rt.child.is_some() && rt.status.state == BotRunState::Running {
            return Err("Le bot est déjà en cours d'exécution.".into());
        }
    }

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
    thread::spawn(move || loop {
        thread::sleep(std::time::Duration::from_millis(400));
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
            let final_status = if code == Some(0) {
                BotStatusPayload {
                    state: BotRunState::Stopped,
                    pid: None,
                    started_at_ms: None,
                    message: "Session terminée proprement (exit 0)".into(),
                }
            } else {
                let msg = format!("Processus interrompu (code={code:?})");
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
) -> Result<BotStatusPayload, String> {
    let pid_opt = {
        let mut rt = runtime_arc.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        if let Some(ref mut ch) = rt.child {
            let pid = ch.id();
            #[cfg(target_os = "windows")]
            {
                let mut killer = Command::new("taskkill");
                killer
                    .args(["/PID", &pid.to_string(), "/T"])
                    .creation_flags(CREATE_NO_WINDOW);
                let _ = killer.status();
            }
            let _ = ch.kill();
            let _ = ch.wait();
            rt.child = None;
            Some(pid)
        } else {
            None
        }
    };

    let status = BotStatusPayload {
        state: BotRunState::Stopped,
        pid: None,
        started_at_ms: None,
        message: match pid_opt {
            Some(p) => format!("Bot arrêté (PID {p})"),
            None => "Déjà arrêté".into(),
        },
    };
    if let Ok(mut rt) = runtime_arc.lock() {
        rt.status = status.clone();
    }
    let _ = app.emit("bot:status", &status);
    Ok(status)
}
