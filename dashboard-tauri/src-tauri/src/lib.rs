mod autopsy_reader;
mod bot_process;
mod bugs_reader;
mod combat_lab;
mod config_store;
mod dev_auth;
mod prereqs;
mod stats_reader;
mod support_bundle;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;
use tauri::menu::{Menu, MenuItem};
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::{AppHandle, Emitter, Manager, State, WindowEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};

use autopsy_reader::{AutopsyMatchDetail, AutopsyMatchSummary};
use bot_process::{BotProgressPayload, BotRunState, BotRuntime, BotStatusPayload};
use bugs_reader::{BugRegistryPayload, NewBugInput};
use combat_lab::{CombatLabRequest, CombatLabResult, PlacementOptimizeResult};
use config_store::{BotConfig, DirtySession};
use dev_auth::{AuthVerifyResult, DevAuthState, DevAuthStatus};
use prereqs::{DeviceInfo, PrereqItem};
use stats_reader::MatchRecord;
use support_bundle::SupportBundleResult;

struct AppState {
    runtime: Arc<Mutex<BotRuntime>>,
    config: Arc<Mutex<BotConfig>>,
    dev_auth: Mutex<DevAuthState>,
    app_config_dir: PathBuf,
    force_quit: AtomicBool,
}

fn pause_bot_internal(
    app: &AppHandle,
    runtime: &Arc<Mutex<BotRuntime>>,
    bot_root: &Path,
) -> Result<BotStatusPayload, String> {
    let pause_flag = bot_root.join("logs").join(".pause");
    if let Some(parent) = pause_flag.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let _ = fs::write(&pause_flag, "paused");

    let status = {
        let mut rt = runtime
            .lock()
            .map_err(|_| "Verrou runtime corrompu".to_string())?;
        if rt.status.state == BotRunState::Running {
            rt.status.state = BotRunState::Paused;
            rt.status.message = "En pause (actions suspendues jusqu'à la reprise)".into();
        }
        rt.status.clone()
    };
    let _ = app.emit("bot:status", &status);
    Ok(status)
}

fn resume_bot_internal(
    app: &AppHandle,
    runtime: &Arc<Mutex<BotRuntime>>,
    bot_root: &Path,
) -> Result<BotStatusPayload, String> {
    let pause_flag = bot_root.join("logs").join(".pause");
    let _ = fs::remove_file(&pause_flag);

    let status = {
        let mut rt = runtime
            .lock()
            .map_err(|_| "Verrou runtime corrompu".to_string())?;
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

fn toggle_pause_from_app(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        let current = state
            .runtime
            .lock()
            .map(|rt| rt.status.state.clone())
            .unwrap_or(BotRunState::Stopped);
        let bot_root = state
            .config
            .lock()
            .map(|c| PathBuf::from(&c.bot_root))
            .unwrap_or_else(|_| PathBuf::from("."));
        match current {
            BotRunState::Running => {
                let _ = pause_bot_internal(app, &state.runtime, &bot_root);
            }
            BotRunState::Paused => {
                let _ = resume_bot_internal(app, &state.runtime, &bot_root);
            }
            _ => {}
        }
    }
}

fn trigger_panic_stop_from_app(app: &AppHandle) {
    if let Some(state) = app.try_state::<AppState>() {
        let runtime = state.runtime.clone();
        let bot_root = state
            .config
            .lock()
            .map(|c| PathBuf::from(&c.bot_root))
            .unwrap_or_else(|_| PathBuf::from("."));
        let cfg_dir = state.app_config_dir.clone();
        let app_c = app.clone();
        thread::spawn(move || {
            let _ = bot_process::stop_bot(&app_c, &runtime, &bot_root, &cfg_dir);
        });
    }
}

fn show_main_window(app: &AppHandle) {
    if let Some(win) = app.get_webview_window("main") {
        let _ = win.show();
        let _ = win.unminimize();
        let _ = win.set_focus();
    }
}

#[tauri::command]
fn get_bot_status(state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let rt = state
        .runtime
        .lock()
        .map_err(|_| "Verrou runtime corrompu".to_string())?;
    Ok(rt.status.clone())
}

#[tauri::command]
async fn start_bot(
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
    let runtime = state.runtime.clone();
    let cfg_dir = state.app_config_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        bot_process::spawn_bot(app, runtime, cfg_dir, &cfg)
    })
    .await
    .map_err(|e| format!("Erreur démarrage tâche : {e}"))?
}

#[tauri::command]
async fn start_coach_mode(
    app: AppHandle,
    state: State<'_, AppState>,
    override_config: Option<BotConfig>,
) -> Result<BotStatusPayload, String> {
    let cfg = match override_config {
        Some(c) => {
            config_store::validate_config(&c)?;
            c
        }
        None => state
            .config
            .lock()
            .map_err(|_| "Verrou config corrompu".to_string())?
            .clone(),
    };
    let runtime = state.runtime.clone();
    tauri::async_runtime::spawn_blocking(move || bot_process::spawn_coach_mode(app, runtime, &cfg))
        .await
        .map_err(|e| format!("Erreur démarrage Coach Live : {e}"))?
}

#[tauri::command]
async fn simulate_combat_lab(request: CombatLabRequest) -> Result<CombatLabResult, String> {
    tauri::async_runtime::spawn_blocking(move || combat_lab::run_combat_simulation(&request))
        .await
        .map_err(|e| format!("Erreur simulation Labo 2D : {e}"))?
}

#[tauri::command]
async fn optimize_placement_lab(
    request: CombatLabRequest,
) -> Result<PlacementOptimizeResult, String> {
    tauri::async_runtime::spawn_blocking(move || combat_lab::optimize_team_a_placement(&request))
        .await
        .map_err(|e| format!("Erreur optimisation placement : {e}"))?
}

#[tauri::command]
async fn list_autopsy_matches(
    state: State<'_, AppState>,
    limit: Option<usize>,
) -> Result<Vec<AutopsyMatchSummary>, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    let lim = limit.unwrap_or(30);
    tauri::async_runtime::spawn_blocking(move || {
        autopsy_reader::list_autopsy_matches(Path::new(&bot_root), lim)
    })
    .await
    .map_err(|e| format!("Erreur lecture autopsies : {e}"))
}

#[tauri::command]
async fn get_autopsy_match(
    state: State<'_, AppState>,
    match_id: String,
) -> Result<AutopsyMatchDetail, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    tauri::async_runtime::spawn_blocking(move || {
        autopsy_reader::get_autopsy_match(Path::new(&bot_root), &match_id)
    })
    .await
    .map_err(|e| format!("Erreur chargement match : {e}"))?
}

#[tauri::command]
fn get_bot_progress(state: State<'_, AppState>) -> Result<Option<BotProgressPayload>, String> {
    let rt = state
        .runtime
        .lock()
        .map_err(|_| "Verrou runtime corrompu".to_string())?;
    Ok(rt.last_progress.clone())
}

#[tauri::command]
async fn get_lab_lost_rounds(
    state: State<'_, AppState>,
    limit: Option<u32>,
) -> Result<serde_json::Value, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    let lim = limit.unwrap_or(15).clamp(1, 50);
    tauri::async_runtime::spawn_blocking(move || {
        stats_reader::run_lab_replay_json(
            Path::new(&bot_root),
            &["--list-lost".into(), "--limit".into(), lim.to_string()],
        )
    })
    .await
    .map_err(|e| format!("Erreur lecture manches perdues : {e}"))?
}

#[tauri::command]
async fn analyze_lab_round(
    state: State<'_, AppState>,
    match_id: Option<String>,
    round: Option<u32>,
    seeds: Option<u32>,
) -> Result<serde_json::Value, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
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
    tauri::async_runtime::spawn_blocking(move || {
        stats_reader::run_lab_replay_json(Path::new(&bot_root), &args)
    })
    .await
    .map_err(|e| format!("Erreur analyse manche perdue : {e}"))?
}

#[tauri::command]
async fn read_flight_frame(
    state: State<'_, AppState>,
    match_id: String,
    filename: String,
) -> Result<String, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    tauri::async_runtime::spawn_blocking(move || {
        autopsy_reader::read_flight_frame_data_url(Path::new(&bot_root), &match_id, &filename)
    })
    .await
    .map_err(|e| format!("Erreur lecture capture : {e}"))?
}

#[tauri::command]
async fn stop_bot(app: AppHandle, state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    let runtime = state.runtime.clone();
    let cfg_dir = state.app_config_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        bot_process::stop_bot(&app, &runtime, Path::new(&bot_root), &cfg_dir)
    })
    .await
    .map_err(|e| format!("Erreur arrêt tâche : {e}"))?
}

#[tauri::command]
async fn reset_tablet_screen(state: State<'_, AppState>) -> Result<String, String> {
    let (serial, prev_stayon) = {
        let cfg_serial = state
            .config
            .lock()
            .map_err(|_| "Verrou config corrompu".to_string())?
            .adb_serial
            .clone();
        let rt = state
            .runtime
            .lock()
            .map_err(|_| "Verrou runtime corrompu".to_string())?;
        (rt.active_serial.clone().or(cfg_serial), rt.prev_stayon.clone())
    };
    let cfg_dir = state.app_config_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        let res = bot_process::restore_device_state(serial.as_deref(), prev_stayon.as_deref());
        if res.is_ok() {
            config_store::clear_dirty_session(&cfg_dir);
        }
        res
    })
    .await
    .map_err(|e| format!("Erreur restauration écran : {e}"))?
}

#[tauri::command]
fn get_dirty_session(state: State<'_, AppState>) -> Result<Option<DirtySession>, String> {
    let is_active = state
        .runtime
        .lock()
        .map(|rt| matches!(rt.status.state, BotRunState::Running | BotRunState::Paused))
        .unwrap_or(false);
    if is_active {
        return Ok(None);
    }
    Ok(config_store::read_dirty_session(&state.app_config_dir))
}

#[tauri::command]
async fn recover_dirty_session(state: State<'_, AppState>) -> Result<String, String> {
    let cfg_dir = state.app_config_dir.clone();
    let cfg_serial = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .adb_serial
        .clone();
    tauri::async_runtime::spawn_blocking(move || {
        let dirty = config_store::read_dirty_session(&cfg_dir);
        let serial = dirty.as_ref().and_then(|d| d.serial.clone()).or(cfg_serial);
        let prev_stayon = dirty.as_ref().and_then(|d| d.prev_stayon.clone());
        let res = bot_process::restore_device_state(serial.as_deref(), prev_stayon.as_deref());
        config_store::clear_dirty_session(&cfg_dir);
        res
    })
    .await
    .map_err(|e| format!("Erreur récupération session : {e}"))?
}

#[tauri::command]
fn dismiss_dirty_session(state: State<'_, AppState>) -> Result<(), String> {
    config_store::clear_dirty_session(&state.app_config_dir);
    Ok(())
}

#[tauri::command]
fn pause_bot(app: AppHandle, state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    pause_bot_internal(&app, &state.runtime, Path::new(&bot_root))
}

#[tauri::command]
fn resume_bot(app: AppHandle, state: State<'_, AppState>) -> Result<BotStatusPayload, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    resume_bot_internal(&app, &state.runtime, Path::new(&bot_root))
}

#[tauri::command]
async fn check_prerequisites(state: State<'_, AppState>) -> Result<Vec<PrereqItem>, String> {
    let (bot_root, serial) = {
        let g = state
            .config
            .lock()
            .map_err(|_| "Verrou config corrompu".to_string())?;
        (g.bot_root.clone(), g.adb_serial.clone())
    };
    tauri::async_runtime::spawn_blocking(move || {
        let (items, _) = prereqs::check_all(Path::new(&bot_root), serial.as_deref());
        items
    })
    .await
    .map_err(|e| format!("Erreur vérification prérequis : {e}"))
}

#[tauri::command]
async fn list_devices() -> Result<Vec<DeviceInfo>, String> {
    tauri::async_runtime::spawn_blocking(|| prereqs::list_adb_devices().unwrap_or_default())
        .await
        .map_err(|e| format!("Erreur détection appareils : {e}"))
}

#[tauri::command]
async fn adb_wifi_connect(address: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || prereqs::adb_wifi_connect(&address))
        .await
        .map_err(|e| format!("Erreur connexion Wi-Fi ADB : {e}"))?
}

#[tauri::command]
async fn adb_wifi_pair(address: String, code: String) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || prereqs::adb_wifi_pair(&address, &code))
        .await
        .map_err(|e| format!("Erreur association Wi-Fi ADB : {e}"))?
}

#[tauri::command]
async fn launch_clash_royale(state: State<'_, AppState>) -> Result<String, String> {
    let serial = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .adb_serial
        .clone();
    tauri::async_runtime::spawn_blocking(move || {
        let target = bot_process::resolve_active_serial(serial.as_deref());
        prereqs::launch_clash_royale(target.as_deref())
    })
    .await
    .map_err(|e| format!("Erreur lancement jeu : {e}"))?
}

#[tauri::command]
async fn capture_test_frame(state: State<'_, AppState>) -> Result<String, String> {
    let serial = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .adb_serial
        .clone();
    tauri::async_runtime::spawn_blocking(move || {
        let target = bot_process::resolve_active_serial(serial.as_deref());
        prereqs::capture_test_frame_data_url(target.as_deref())
    })
    .await
    .map_err(|e| format!("Erreur capture test : {e}"))?
}

#[tauri::command]
async fn export_support_bundle(state: State<'_, AppState>) -> Result<SupportBundleResult, String> {
    let cfg = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .clone();
    let cfg_dir = state.app_config_dir.clone();
    tauri::async_runtime::spawn_blocking(move || {
        support_bundle::export_support_bundle(&cfg_dir, Path::new(&cfg.bot_root), &cfg)
    })
    .await
    .map_err(|e| format!("Erreur diagnostic support : {e}"))?
}

#[tauri::command]
async fn get_match_history(
    state: State<'_, AppState>,
    limit: Option<usize>,
) -> Result<Vec<MatchRecord>, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    let lim = limit.unwrap_or(200);
    tauri::async_runtime::spawn_blocking(move || {
        stats_reader::read_match_history(Path::new(&bot_root), lim)
    })
    .await
    .map_err(|e| format!("Erreur lecture historique : {e}"))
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
        let auth = state
            .dev_auth
            .lock()
            .map_err(|_| "Verrou auth corrompu".to_string())?;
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
        let auth = state
            .dev_auth
            .lock()
            .map_err(|_| "Verrou auth corrompu".to_string())?;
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
    let mut auth = state
        .dev_auth
        .lock()
        .map_err(|_| "Verrou auth corrompu".to_string())?;
    Ok(auth.status(&state.app_config_dir, Path::new(&cfg.bot_root)))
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
    let mut auth = state
        .dev_auth
        .lock()
        .map_err(|_| "Verrou auth corrompu".to_string())?;
    Ok(auth.verify_and_unlock(&state.app_config_dir, Path::new(&cfg.bot_root), &password))
}

#[tauri::command]
fn lock_dev_mode(state: State<'_, AppState>) -> Result<(), String> {
    let mut auth = state
        .dev_auth
        .lock()
        .map_err(|_| "Verrou auth corrompu".to_string())?;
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
    let mut auth = state
        .dev_auth
        .lock()
        .map_err(|_| "Verrou auth corrompu".to_string())?;
    auth.change_password(
        &state.app_config_dir,
        Path::new(&cfg.bot_root),
        &current_password,
        &new_password,
    )
}

#[tauri::command]
async fn run_auto_audit(
    state: State<'_, AppState>,
    last_matches: Option<u32>,
) -> Result<serde_json::Value, String> {
    let bot_root = state
        .config
        .lock()
        .map_err(|_| "Verrou config corrompu".to_string())?
        .bot_root
        .clone();
    let last = last_matches.unwrap_or(5);
    tauri::async_runtime::spawn_blocking(move || {
        stats_reader::run_auto_audit_json(Path::new(&bot_root), last)
    })
    .await
    .map_err(|e| format!("Erreur tâche Auto-Audit : {e}"))?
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
    let path = config_store::write_config(&state.app_config_dir, &config)?;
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

fn start_device_watcher(
    app: AppHandle,
    runtime: Arc<Mutex<BotRuntime>>,
    config: Arc<Mutex<BotConfig>>,
) {
    thread::spawn(move || {
        let mut last_prereqs: Option<Vec<PrereqItem>> = None;
        let mut last_devices: Option<Vec<DeviceInfo>> = None;
        loop {
            thread::sleep(Duration::from_secs(4));
            let is_active = runtime
                .lock()
                .map(|rt| matches!(rt.status.state, BotRunState::Running | BotRunState::Paused))
                .unwrap_or(false);
            if is_active {
                continue;
            }
            let (bot_root, serial) = match config.lock() {
                Ok(g) => (g.bot_root.clone(), g.adb_serial.clone()),
                Err(_) => continue,
            };
            let (items, devs) = prereqs::check_all(Path::new(&bot_root), serial.as_deref());
            if last_prereqs.as_ref() != Some(&items) {
                let _ = app.emit("prereqs:updated", &items);
                last_prereqs = Some(items);
            }
            if last_devices.as_ref() != Some(&devs) {
                let _ = app.emit("devices:updated", &devs);
                last_devices = Some(devs);
            }
        }
    });
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let panic_stop_sc = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyX);
    let panic_pause_sc = Shortcut::new(Some(Modifiers::CONTROL | Modifiers::ALT), Code::KeyP);
    let panic_stop_id = panic_stop_sc.id();
    let panic_pause_id = panic_pause_sc.id();

    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show_main_window(app);
        }))
        .plugin(
            tauri_plugin_global_shortcut::Builder::new()
                .with_handler(move |app, shortcut, event| {
                    if event.state() != ShortcutState::Pressed {
                        return;
                    }
                    if shortcut.id() == panic_stop_id {
                        trigger_panic_stop_from_app(app);
                    } else if shortcut.id() == panic_pause_id {
                        toggle_pause_from_app(app);
                    }
                })
                .build(),
        )
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_notification::init())
        .plugin(tauri_plugin_opener::init())
        .setup(move |app| {
            let app_config_dir = app
                .path()
                .app_config_dir()
                .unwrap_or_else(|_| {
                    PathBuf::from(config_store::detect_default_bot_root()).join("config")
                });
            let initial_cfg = config_store::load_config(&app_config_dir);
            let start_minimized = initial_cfg.start_minimized;

            let config_arc = Arc::new(Mutex::new(initial_cfg));
            let runtime_arc = Arc::new(Mutex::new(BotRuntime::default()));

            bugs_reader::start_bug_watcher(app.handle().clone(), config_arc.clone());
            start_device_watcher(app.handle().clone(), runtime_arc.clone(), config_arc.clone());

            app.manage(AppState {
                runtime: runtime_arc,
                config: config_arc,
                dev_auth: Mutex::new(DevAuthState::default()),
                app_config_dir,
                force_quit: AtomicBool::new(false),
            });

            // Global panic shortcuts (best-effort; never fail app startup if claimed elsewhere)
            let _ = app.global_shortcut().register(panic_stop_sc);
            let _ = app.global_shortcut().register(panic_pause_sc);

            // Native Windows System Tray with instant controls
            let show_i = MenuItem::with_id(app, "show", "Ouvrir Merge Tactics Control", true, None::<&str>)?;
            let pause_i = MenuItem::with_id(app, "pause_resume", "Pause / Reprendre (Ctrl+Alt+P)", true, None::<&str>)?;
            let stop_i = MenuItem::with_id(app, "stop", "Arrêter le bot (Ctrl+Alt+X)", true, None::<&str>)?;
            let reset_i = MenuItem::with_id(app, "reset_screen", "SOS Restaurer l'écran", true, None::<&str>)?;
            let quit_i = MenuItem::with_id(app, "quit", "Quitter", true, None::<&str>)?;
            let menu = Menu::with_items(app, &[&show_i, &pause_i, &stop_i, &reset_i, &quit_i])?;

            let mut tray_builder = TrayIconBuilder::new()
                .tooltip("Merge Tactics Control")
                .menu(&menu)
                .show_menu_on_left_click(false)
                .on_menu_event(|app, event| match event.id.as_ref() {
                    "show" => show_main_window(app),
                    "pause_resume" => toggle_pause_from_app(app),
                    "stop" => trigger_panic_stop_from_app(app),
                    "reset_screen" => {
                        if let Some(state) = app.try_state::<AppState>() {
                            let serial = state
                                .config
                                .lock()
                                .ok()
                                .and_then(|c| c.adb_serial.clone());
                            let cfg_dir = state.app_config_dir.clone();
                            thread::spawn(move || {
                                if bot_process::restore_device_state(serial.as_deref(), None).is_ok() {
                                    config_store::clear_dirty_session(&cfg_dir);
                                }
                            });
                        }
                    }
                    "quit" => {
                        if let Some(state) = app.try_state::<AppState>() {
                            state.force_quit.store(true, Ordering::SeqCst);
                            let runtime = state.runtime.clone();
                            let bot_root = state
                                .config
                                .lock()
                                .map(|c| PathBuf::from(&c.bot_root))
                                .unwrap_or_else(|_| PathBuf::from("."));
                            let cfg_dir = state.app_config_dir.clone();
                            let app_c = app.clone();
                            thread::spawn(move || {
                                let has_child = runtime
                                    .lock()
                                    .map(|rt| rt.child.is_some())
                                    .unwrap_or(false);
                                if has_child {
                                    let _ = bot_process::stop_bot(&app_c, &runtime, &bot_root, &cfg_dir);
                                }
                                app_c.exit(0);
                            });
                        } else {
                            app.exit(0);
                        }
                    }
                    _ => {}
                })
                .on_tray_icon_event(|tray, event| {
                    if let TrayIconEvent::Click {
                        button: MouseButton::Left,
                        button_state: MouseButtonState::Up,
                        ..
                    } = event
                    {
                        show_main_window(tray.app_handle());
                    }
                });

            if let Some(icon) = app.default_window_icon() {
                tray_builder = tray_builder.icon(icon.clone());
            }
            let _ = tray_builder.build(app);

            if start_minimized {
                if let Some(win) = app.get_webview_window("main") {
                    let _ = win.minimize();
                }
            }
            Ok(())
        })
        .on_window_event(move |window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                if let Some(state) = window.try_state::<AppState>() {
                    let force = state.force_quit.load(Ordering::SeqCst);
                    let has_child = state
                        .runtime
                        .lock()
                        .map(|rt| rt.child.is_some())
                        .unwrap_or(false);
                    let min_to_tray = state
                        .config
                        .lock()
                        .map(|c| c.minimize_to_tray)
                        .unwrap_or(true);

                    // Protect active matches: hide to System Tray instead of abruptly killing
                    if !force && has_child && min_to_tray {
                        api.prevent_close();
                        let _ = window.hide();
                        return;
                    }

                    if has_child {
                        let bot_root = state
                            .config
                            .lock()
                            .map(|c| c.bot_root.clone())
                            .unwrap_or_else(|_| ".".to_string());
                        let _ = bot_process::stop_bot(
                            window.app_handle(),
                            &state.runtime,
                            Path::new(&bot_root),
                            &state.app_config_dir,
                        );
                    }
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            get_bot_status,
            get_bot_progress,
            start_bot,
            start_coach_mode,
            stop_bot,
            simulate_combat_lab,
            optimize_placement_lab,
            get_lab_lost_rounds,
            analyze_lab_round,
            list_autopsy_matches,
            get_autopsy_match,
            read_flight_frame,
            reset_tablet_screen,
            get_dirty_session,
            recover_dirty_session,
            dismiss_dirty_session,
            pause_bot,
            resume_bot,
            check_prerequisites,
            list_devices,
            adb_wifi_connect,
            adb_wifi_pair,
            launch_clash_royale,
            capture_test_frame,
            export_support_bundle,
            get_match_history,
            get_bug_registry,
            update_bug_status,
            add_bug_entry,
            get_dev_auth_status,
            verify_dev_password,
            lock_dev_mode,
            change_dev_password,
            run_auto_audit,
            read_config,
            save_config,
            export_logs,
            open_logs_folder,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Merge Tactics Control");
}
