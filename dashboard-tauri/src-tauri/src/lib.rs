mod bot_process;
mod bugs_reader;
mod config_store;
mod dev_auth;
mod prereqs;
mod stats_reader;

use std::fs;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State, WindowEvent};

use bot_process::{BotProgressPayload, BotRunState, BotRuntime, BotStatusPayload};
use bugs_reader::{BugRegistryPayload, NewBugInput};
use config_store::BotConfig;
use dev_auth::{AuthVerifyResult, DevAuthState, DevAuthStatus};
use prereqs::PrereqItem;
use stats_reader::MatchRecord;

struct AppState {
    runtime: Arc<Mutex<BotRuntime>>,
    config: Arc<Mutex<BotConfig>>,
    dev_auth: Mutex<DevAuthState>,
}

#[tauri::command]
fn get_bot_status(state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let rt = state.runtime.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
    Ok(rt.status.clone())
}

#[tauri::command]
fn get_bot_progress(state: State<'_, AppState>) -> Result<Option<BotProgressPayload>, String> {
    let rt = state.runtime.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
    Ok(rt.last_progress.clone())
}

#[tauri::command]
fn start_bot(
    app: AppHandle,
    state: State<'_, AppState>,
    override_config: Option<BotConfig>,
) -> Result<BotStatusPayload, String> {
    let cfg = match override_config {
        Some(c) => {
            config_store::validate_config(&c)?;
            if let Ok(mut g) = state.config.lock() {
                *g = c.clone();
            }
            c
        }
        None => state
            .config
            .lock()
            .map_err(|_| "Verrou config corrompu".to_string())?
            .clone(),
    };
    bot_process::spawn_bot(app, state.runtime.clone(), &cfg)
}

#[tauri::command]
fn stop_bot(app: AppHandle, state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    bot_process::stop_bot(&app, &state.runtime, Path::new(&cfg.bot_root))
}

#[tauri::command]
fn reset_tablet_screen() -> Result<String, String> {
    bot_process::reset_tablet_resolution()
}

#[tauri::command]
fn pause_bot(app: AppHandle, state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let pause_flag = Path::new(&cfg.bot_root).join("logs").join(".pause");
    if let Some(parent) = pause_flag.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&pause_flag, "paused");

    let status = {
        let mut rt = state.runtime.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        if rt.status.state == BotRunState::Running {
            rt.status.state = BotRunState::Paused;
            rt.status.message = "En pause (actions suspendues jusqu'à la reprise)".into();
        }
        rt.status.clone()
    };
    let _ = app.emit("bot:status", &status);
    Ok(status)
}

#[tauri::command]
fn resume_bot(app: AppHandle, state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let pause_flag = Path::new(&cfg.bot_root).join("logs").join(".pause");
    let _ = fs::remove_file(&pause_flag);

    let status = {
        let mut rt = state.runtime.lock().map_err(|_| "Verrou runtime corrompu".to_string())?;
        if rt.status.state == BotRunState::Paused {
            rt.status.state = BotRunState::Running;
            rt.status.message = format!(
                "Actif (PID {}) · reprise",
                rt.status.pid.unwrap_or_default()
            );
        }
        rt.status.clone()
    };
    let _ = app.emit("bot:status", &status);
    Ok(status)
}

#[tauri::command]
fn check_prerequisites(state: State<'_, AppState>) -> Result<Vec<PrereqItem>, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    Ok(prereqs::check_all(Path::new(&cfg.bot_root)))
}

#[tauri::command]
fn get_match_history(
    state: State<'_, AppState>,
    limit: Option<usize>,
) -> Result<Vec<MatchRecord>, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    Ok(stats_reader::read_match_history(
        Path::new(&cfg.bot_root),
        limit.unwrap_or(25),
    ))
}

#[tauri::command]
fn get_bug_registry(state: State<'_, AppState>) -> Result<BugRegistryPayload, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    Ok(bugs_reader::read_bug_registry(Path::new(&cfg.bot_root)))
}

#[tauri::command]
fn update_bug_status(
    app: AppHandle,
    state: State<'_, AppState>,
    bug_id: String,
    new_status: String,
) -> Result<BugRegistryPayload, String> {
    {
        let auth = state.dev_auth.lock().map_err(|_| "Verrou auth corrompu".to_string())?;
        if !auth.unlocked {
            return Err("Déverrouille le Mode Développeur pour modifier le registre.".to_string());
        }
    }
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let updated = bugs_reader::update_bug_status(Path::new(&cfg.bot_root), &bug_id, &new_status)?;
    let _ = app.emit("bugs:updated", &updated);
    Ok(updated)
}

#[tauri::command]
fn add_bug_entry(
    app: AppHandle,
    state: State<'_, AppState>,
    input: NewBugInput,
) -> Result<BugRegistryPayload, String> {
    {
        let auth = state.dev_auth.lock().map_err(|_| "Verrou auth corrompu".to_string())?;
        if !auth.unlocked {
            return Err("Déverrouille le Mode Développeur pour ajouter un bug.".to_string());
        }
    }
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let updated = bugs_reader::add_bug_entry(Path::new(&cfg.bot_root), &input)?;
    let _ = app.emit("bugs:updated", &updated);
    Ok(updated)
}

#[tauri::command]
fn get_dev_auth_status(state: State<'_, AppState>) -> Result<DevAuthStatus, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let mut auth = state.dev_auth.lock().map_err(|_| "Verrou auth corrompu".to_string())?;
    Ok(auth.status(Path::new(&cfg.bot_root)))
}

#[tauri::command]
fn verify_dev_password(
    state: State<'_, AppState>,
    password: String,
) -> Result<AuthVerifyResult, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let mut auth = state.dev_auth.lock().map_err(|_| "Verrou auth corrompu".to_string())?;
    Ok(auth.verify_and_unlock(Path::new(&cfg.bot_root), &password))
}

#[tauri::command]
fn lock_dev_mode(state: State<'_, AppState>) -> Result<(), String> {
    let mut auth = state.dev_auth.lock().map_err(|_| "Verrou auth corrompu".to_string())?;
    auth.lock();
    Ok(())
}

#[tauri::command]
fn change_dev_password(
    state: State<'_, AppState>,
    current_password: String,
    new_password: String,
) -> Result<String, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let mut auth = state.dev_auth.lock().map_err(|_| "Verrou auth corrompu".to_string())?;
    auth.change_password(Path::new(&cfg.bot_root), &current_password, &new_password)
}

#[tauri::command]
fn run_auto_audit(
    state: State<'_, AppState>,
    last_matches: Option<u32>,
) -> Result<serde_json::Value, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    stats_reader::run_auto_audit_json(Path::new(&cfg.bot_root), last_matches.unwrap_or(5))
}

#[tauri::command]
fn get_lab_lost_rounds(
    state: State<'_, AppState>,
    limit: Option<u32>,
) -> Result<serde_json::Value, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let lim = limit.unwrap_or(15).clamp(1, 50);
    stats_reader::run_lab_replay_json(
        Path::new(&cfg.bot_root),
        &["--list-lost".into(), "--limit".into(), lim.to_string()],
    )
}

#[tauri::command]
fn analyze_lab_round(
    state: State<'_, AppState>,
    match_id: Option<String>,
    round: Option<u32>,
    seeds: Option<u32>,
) -> Result<serde_json::Value, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let mut args = vec![
        "--analyze".into(),
        "--seeds".into(),
        seeds.unwrap_or(80).clamp(16, 400).to_string(),
    ];
    if let (Some(mid), Some(rnd)) = (match_id, round) {
        args.push("--match-id".into());
        args.push(mid);
        args.push("--round".into());
        args.push(rnd.to_string());
    }
    stats_reader::run_lab_replay_json(Path::new(&cfg.bot_root), &args)
}

#[tauri::command]
fn simulate_lab_custom(
    state: State<'_, AppState>,
    payload_json: String,
) -> Result<serde_json::Value, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    stats_reader::run_lab_replay_json(
        Path::new(&cfg.bot_root),
        &["--simulate-custom".into(), payload_json],
    )
}

#[tauri::command]
fn read_config(state: State<'_, AppState>) -> Result<BotConfig, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    Ok(cfg)
}

#[tauri::command]
fn save_config(state: State<'_, AppState>, config: BotConfig) -> Result<String, String> {
    let path = config_store::write_config(&config)?;
    if let Ok(mut g) = state.config.lock() {
        *g = config;
    }
    Ok(path)
}

#[tauri::command]
fn export_logs(state: State<'_, AppState>, content: String) -> Result<String, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let logs_dir = Path::new(&cfg.bot_root).join("logs");
    fs::create_dir_all(&logs_dir).map_err(|e| format!("Création dossier logs impossible : {e}"))?;
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let out_path = logs_dir.join(format!("dashboard_export_{ts}.log"));
    fs::write(&out_path, content).map_err(|e| format!("Écriture export impossible : {e}"))?;
    Ok(out_path.to_string_lossy().to_string())
}

#[tauri::command]
fn open_logs_folder(state: State<'_, AppState>) -> Result<(), String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let flight = Path::new(&cfg.bot_root).join("logs").join("flight_recorder");
    let target = if flight.is_dir() {
        flight
    } else {
        Path::new(&cfg.bot_root).join("logs")
    };
    let _ = fs::create_dir_all(&target);
    #[cfg(target_os = "windows")]
    {
        std::process::Command::new("explorer")
            .arg(&target)
            .spawn()
            .map_err(|e| format!("Ouverture explorateur impossible : {e}"))?;
    }
    Ok(())
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let initial_cfg = config_store::load_config();
    let start_minimized = initial_cfg.start_minimized;
    let config_arc = Arc::new(Mutex::new(initial_cfg));
    let runtime_arc = Arc::new(Mutex::new(BotRuntime::default()));
    let watcher_cfg = config_arc.clone();
    let close_cfg = config_arc.clone();
    let close_rt = runtime_arc.clone();

    tauri::Builder::default()
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_opener::init())
        .manage(AppState {
            runtime: runtime_arc,
            config: config_arc,
            dev_auth: Mutex::new(DevAuthState::default()),
        })
        .setup(move |app| {
            bugs_reader::start_bug_watcher(app.handle().clone(), watcher_cfg.clone());
            if start_minimized {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.minimize();
                }
            }
            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { .. } = event {
                let has_child = close_rt
                    .lock()
                    .map(|rt| rt.child.is_some())
                    .unwrap_or(false);
                if has_child {
                    let bot_root = close_cfg
                        .lock()
                        .map(|c| c.bot_root.clone())
                        .unwrap_or_else(|_| ".".to_string());
                    let _ = bot_process::stop_bot(
                        window.app_handle(),
                        &close_rt,
                        Path::new(&bot_root),
                    );
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_bot_status,
            get_bot_progress,
            start_bot,
            stop_bot,
            reset_tablet_screen,
            pause_bot,
            resume_bot,
            check_prerequisites,
            get_match_history,
            get_bug_registry,
            update_bug_status,
            add_bug_entry,
            get_dev_auth_status,
            verify_dev_password,
            lock_dev_mode,
            change_dev_password,
            run_auto_audit,
            get_lab_lost_rounds,
            analyze_lab_round,
            simulate_lab_custom,
            read_config,
            save_config,
            export_logs,
            open_logs_folder,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Merge Tactics Control");
}
