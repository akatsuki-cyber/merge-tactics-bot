use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

fn default_theme() -> String {
    "dark".to_string()
}

fn default_language() -> String {
    "fr".to_string()
}

fn default_min_battery() -> u32 {
    15
}

fn default_max_hours() -> f32 {
    6.0
}

fn default_max_temp_c() -> u32 {
    43
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BotConfig {
    pub bot_root: String,
    pub planner: String,
    pub transport: String,
    pub ruler: String,
    pub default_matches: u32,
    pub record_flight: bool,
    pub auto_search: bool,
    pub collect_dataset: bool,
    pub start_minimized: bool,
    pub notify_on_error: bool,
    pub high_contrast: bool,
    #[serde(default)]
    pub dev_mode: bool,
    #[serde(default)]
    pub adb_serial: Option<String>,
    #[serde(default = "default_theme")]
    pub theme: String,
    #[serde(default = "default_language")]
    pub language: String,
    #[serde(default)]
    pub overnight_mode: bool,
    #[serde(default = "default_min_battery")]
    pub min_battery: u32,
    #[serde(default = "default_max_hours")]
    pub max_hours: f32,
    #[serde(default = "default_max_temp_c")]
    pub max_temp_c: u32,
    #[serde(default = "default_true")]
    pub minimize_to_tray: bool,
    #[serde(default)]
    pub onboarding_done: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DirtySession {
    pub serial: Option<String>,
    pub prev_stayon: Option<String>,
    pub started_at_ms: u64,
}

impl Default for BotConfig {
    fn default() -> Self {
        Self {
            bot_root: detect_default_bot_root(),
            planner: "expectimax".to_string(),
            transport: "auto".to_string(),
            ruler: "royale_king".to_string(),
            default_matches: 5,
            record_flight: true,
            auto_search: true,
            collect_dataset: false,
            start_minimized: false,
            notify_on_error: true,
            high_contrast: false,
            dev_mode: false,
            adb_serial: None,
            theme: default_theme(),
            language: default_language(),
            overnight_mode: false,
            min_battery: default_min_battery(),
            max_hours: default_max_hours(),
            max_temp_c: default_max_temp_c(),
            minimize_to_tray: true,
            onboarding_done: false,
        }
    }
}

pub fn detect_default_bot_root() -> String {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.to_path_buf());
            if let Some(p1) = dir.parent() {
                candidates.push(p1.to_path_buf());
                if let Some(p2) = p1.parent() {
                    candidates.push(p2.to_path_buf());
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        candidates.push(cwd.clone());
        if let Some(p1) = cwd.parent() {
            candidates.push(p1.to_path_buf());
            if let Some(p2) = p1.parent() {
                candidates.push(p2.to_path_buf());
            }
        }
    }
    for cand in &candidates {
        if cand.join("run_tablet.py").is_file() {
            return cand.to_string_lossy().to_string();
        }
    }
    candidates
        .first()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| ".".to_string())
}

pub fn resolve_python_exe(bot_root: &Path) -> PathBuf {
    let candidates = [
        bot_root.join(".venv").join("Scripts").join("python.exe"),
        bot_root.join("venv").join("Scripts").join("python.exe"),
        bot_root.join(".venv").join("bin").join("python"),
    ];
    for c in candidates {
        if c.is_file() {
            return c;
        }
    }
    PathBuf::from("python")
}

pub fn app_config_file_path(app_config_dir: &Path) -> PathBuf {
    app_config_dir.join("dashboard_config.json")
}

pub fn legacy_config_file_path(bot_root: &Path) -> PathBuf {
    bot_root.join("config").join("dashboard_config.json")
}

fn dirty_session_file_path(app_config_dir: &Path) -> PathBuf {
    app_config_dir.join("session_dirty.json")
}

pub fn validate_config(cfg: &BotConfig) -> Result<(), String> {
    if !matches!(cfg.planner.as_str(), "expectimax" | "search" | "greedy") {
        return Err(format!("Planner invalide : {}", cfg.planner));
    }
    if !matches!(cfg.transport.as_str(), "auto" | "scrcpy" | "adb") {
        return Err(format!("Transport invalide : {}", cfg.transport));
    }
    if !matches!(
        cfg.ruler.as_str(),
        "royale_king"
            | "barbarian_king"
            | "spirit_empress"
            | "dagger_duchess"
            | "elixir_loong"
            | "goblin_queen"
            | "standard"
    ) {
        return Err(format!("Ruler non supporté : {}", cfg.ruler));
    }
    if !matches!(cfg.theme.as_str(), "dark" | "light" | "system") {
        return Err(format!("Thème invalide : {}", cfg.theme));
    }
    if !matches!(cfg.language.as_str(), "fr" | "en" | "es") {
        return Err(format!("Langue invalide : {}", cfg.language));
    }
    if cfg.default_matches > 999 {
        return Err("Le nombre de matchs doit être compris entre 0 (infini) et 999.".to_string());
    }
    if !(5..=80).contains(&cfg.min_battery) {
        return Err("La batterie minimale doit être comprise entre 5% et 80%.".to_string());
    }
    if !(0.5..=24.0).contains(&cfg.max_hours) {
        return Err("La durée maximale doit être comprise entre 0.5h et 24h.".to_string());
    }
    if !(35..=55).contains(&cfg.max_temp_c) {
        return Err("La température maximale doit être comprise entre 35°C et 55°C.".to_string());
    }
    if cfg.bot_root.trim().is_empty() {
        return Err("Le chemin racine du bot ne peut pas être vide.".to_string());
    }
    if let Some(ref serial) = cfg.adb_serial {
        let trimmed = serial.trim();
        if trimmed.len() > 64 || trimmed.chars().any(|c| c.is_control()) {
            return Err("Identifiant d'appareil ADB invalide.".to_string());
        }
    }
    Ok(())
}

fn atomic_write_json(path: &Path, json: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Création dossier config impossible : {e}"))?;
    }
    let tmp = path.with_extension("json.tmp");
    if fs::write(&tmp, json).is_ok() && fs::rename(&tmp, path).is_ok() {
        return Ok(());
    }
    let _ = fs::remove_file(&tmp);
    fs::write(path, json).map_err(|e| format!("Écriture config impossible : {e}"))
}

pub fn load_config(app_config_dir: &Path) -> BotConfig {
    let primary = app_config_file_path(app_config_dir);
    if let Ok(raw) = fs::read_to_string(&primary) {
        if let Ok(parsed) = serde_json::from_str::<BotConfig>(&raw) {
            if validate_config(&parsed).is_ok() {
                return parsed;
            }
        }
    }

    let default_cfg = BotConfig::default();
    let legacy = legacy_config_file_path(Path::new(&default_cfg.bot_root));
    if let Ok(raw) = fs::read_to_string(&legacy) {
        if let Ok(mut parsed) = serde_json::from_str::<BotConfig>(&raw) {
            if validate_config(&parsed).is_ok() {
                parsed.onboarding_done = true;
                let _ = write_config(app_config_dir, &parsed);
                return parsed;
            }
        }
    }

    default_cfg
}

pub fn write_config(app_config_dir: &Path, cfg: &BotConfig) -> Result<String, String> {
    validate_config(cfg)?;
    let mut normalized = cfg.clone();
    normalized.adb_serial = normalized
        .adb_serial
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let json = serde_json::to_string_pretty(&normalized)
        .map_err(|e| format!("Sérialisation JSON impossible : {e}"))?;

    let primary = app_config_file_path(app_config_dir);
    atomic_write_json(&primary, &json)?;

    let root = Path::new(&normalized.bot_root);
    if root.join("run_tablet.py").is_file() {
        let _ = atomic_write_json(&legacy_config_file_path(root), &json);
    }

    Ok(primary.to_string_lossy().to_string())
}

pub fn write_dirty_session(app_config_dir: &Path, info: &DirtySession) {
    if let Ok(json) = serde_json::to_string_pretty(info) {
        let _ = atomic_write_json(&dirty_session_file_path(app_config_dir), &json);
    }
}

pub fn read_dirty_session(app_config_dir: &Path) -> Option<DirtySession> {
    let raw = fs::read_to_string(dirty_session_file_path(app_config_dir)).ok()?;
    serde_json::from_str::<DirtySession>(&raw).ok()
}

pub fn clear_dirty_session(app_config_dir: &Path) {
    let _ = fs::remove_file(dirty_session_file_path(app_config_dir));
}
