use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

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
        }
    }
}

pub fn detect_default_bot_root() -> String {
    let mut candidates: Vec<PathBuf> = Vec::new();
    // 1. Check alongside the executable itself and its parent folders (portable .exe or dist_exe/)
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
    // 2. Check current working directory and its parent folders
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

pub fn config_file_path(bot_root: &Path) -> PathBuf {
    bot_root.join("config").join("dashboard_config.json")
}

pub fn validate_config(cfg: &BotConfig) -> Result<(), String> {
    if !matches!(cfg.planner.as_str(), "expectimax" | "search" | "greedy") {
        return Err(format!("Planner invalide : {}", cfg.planner));
    }
    if !matches!(cfg.transport.as_str(), "auto" | "scrcpy" | "adb") {
        return Err(format!("Transport invalide : {}", cfg.transport));
    }
    if cfg.ruler != "royale_king" {
        return Err(format!("Ruler non supporté : {}", cfg.ruler));
    }
    if cfg.default_matches > 999 {
        return Err("Le nombre de matchs doit être compris entre 0 (infini) et 999.".to_string());
    }
    if cfg.bot_root.trim().is_empty() {
        return Err("Le chemin racine du bot ne peut pas être vide.".to_string());
    }
    Ok(())
}

pub fn load_config() -> BotConfig {
    let default_cfg = BotConfig::default();
    let path = config_file_path(Path::new(&default_cfg.bot_root));
    if let Ok(raw) = fs::read_to_string(&path) {
        if let Ok(parsed) = serde_json::from_str::<BotConfig>(&raw) {
            if validate_config(&parsed).is_ok() {
                return parsed;
            }
        }
    }
    default_cfg
}

pub fn write_config(cfg: &BotConfig) -> Result<String, String> {
    validate_config(cfg)?;
    let root = Path::new(&cfg.bot_root);
    let path = config_file_path(root);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Création dossier config impossible : {e}"))?;
    }
    let json = serde_json::to_string_pretty(cfg)
        .map_err(|e| format!("Sérialisation JSON impossible : {e}"))?;
    fs::write(&path, json).map_err(|e| format!("Écriture config impossible : {e}"))?;
    Ok(path.to_string_lossy().to_string())
}
