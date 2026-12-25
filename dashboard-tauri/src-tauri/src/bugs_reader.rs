use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tauri::{AppHandle, Emitter};

use crate::config_store::BotConfig;

const EMBEDDED_REGISTRY: &str = include_str!("../../../data/bugs_registry.json");

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BugEntry {
    pub id: String,
    pub category: String,
    pub category_label: String,
    pub status: String,
    pub severity: String,
    pub title: String,
    pub symptom: String,
    pub occurrences: u32,
    pub last_seen: String,
    pub fix_summary: String,
    pub tech_ref: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditSessionEntry {
    pub timestamp: String,
    pub label: String,
    pub result: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BugRegistryPayload {
    pub updated_at: String,
    pub bugs: Vec<BugEntry>,
    pub sessions: Vec<AuditSessionEntry>,
    #[serde(default)]
    pub synced_match_ids: Vec<String>,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct NewBugInput {
    pub category: String,
    pub severity: String,
    pub title: String,
    pub symptom: String,
    pub tech_ref: String,
}

fn registry_path(bot_root: &Path) -> PathBuf {
    bot_root.join("data").join("bugs_registry.json")
}

fn format_utc_now() -> (String, String) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = secs.div_euclid(86_400);
    let tod = secs.rem_euclid(86_400);
    let hour = tod / 3600;
    let minute = (tod % 3600) / 60;

    // Howard Hinnant civil-from-days algorithm
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };

    let full = format!("{year:04}-{m:02}-{d:02} {hour:02}:{minute:02}");
    let short = format!("{d:02}/{m:02} {hour:02}:{minute:02}");
    (full, short)
}

fn category_meta(category: &str) -> Option<(&'static str, &'static str)> {
    match category {
        "board" => Some(("Plateau & Swaps", "BRD")),
        "shop" => Some(("Shop & Économie", "SHP")),
        "vision" => Some(("Vision & Étoiles", "VIS")),
        "equip_net" => Some(("Équipements & Réseau", "EQP")),
        _ => None,
    }
}

fn validate_clean_text(s: &str, min_len: usize, max_len: usize, field: &str) -> Result<String, String> {
    let trimmed = s.trim();
    let count = trimmed.chars().count();
    if count < min_len || count > max_len {
        return Err(format!(
            "{field} doit contenir entre {min_len} et {max_len} caractères."
        ));
    }
    if trimmed.chars().any(|c| c.is_control() && c != '\n') {
        return Err(format!("{field} contient des caractères non autorisés."));
    }
    Ok(trimmed.to_string())
}

pub fn read_bug_registry(bot_root: &Path) -> BugRegistryPayload {
    let live_path = registry_path(bot_root);
    if let Ok(raw) = fs::read_to_string(&live_path) {
        if let Ok(mut parsed) = serde_json::from_str::<BugRegistryPayload>(&raw) {
            parsed.source = "live".to_string();
            return parsed;
        }
    }
    let mut fallback = serde_json::from_str::<BugRegistryPayload>(EMBEDDED_REGISTRY).unwrap_or(
        BugRegistryPayload {
            updated_at: String::new(),
            bugs: Vec::new(),
            sessions: Vec::new(),
            synced_match_ids: Vec::new(),
            source: "embedded".to_string(),
        },
    );
    fallback.source = "embedded".to_string();
    fallback
}

fn write_bug_registry(bot_root: &Path, payload: &BugRegistryPayload) -> Result<(), String> {
    let path = registry_path(bot_root);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Création dossier data impossible : {e}"))?;
    }
    let mut to_save = payload.clone();
    to_save.source.clear();
    let json = serde_json::to_string_pretty(&to_save)
        .map_err(|e| format!("Sérialisation JSON bugs impossible : {e}"))?;
    let tmp_path = path.with_extension("json.tmp");
    fs::write(&tmp_path, &json).map_err(|e| format!("Écriture temporaire impossible : {e}"))?;
    if fs::rename(&tmp_path, &path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        fs::write(&path, &json).map_err(|e| format!("Écriture registre bugs impossible : {e}"))?;
    }
    Ok(())
}

pub fn update_bug_status(
    bot_root: &Path,
    bug_id: &str,
    new_status: &str,
) -> Result<BugRegistryPayload, String> {
    if !matches!(new_status, "open" | "to_test" | "fixed") {
        return Err("Statut invalide (attendu : open, to_test ou fixed).".to_string());
    }
    let clean_id = bug_id.trim();
    if clean_id.is_empty()
        || clean_id.len() > 24
        || !clean_id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err("Identifiant de bug invalide.".to_string());
    }

    let mut reg = read_bug_registry(bot_root);
    let mut found = false;
    for b in &mut reg.bugs {
        if b.id == clean_id {
            b.status = new_status.to_string();
            found = true;
            break;
        }
    }
    if !found {
        return Err(format!("Bug introuvable : {clean_id}"));
    }
    let (full_ts, _) = format_utc_now();
    reg.updated_at = full_ts;
    write_bug_registry(bot_root, &reg)?;
    reg.source = "live".to_string();
    Ok(reg)
}

pub fn add_bug_entry(bot_root: &Path, input: &NewBugInput) -> Result<BugRegistryPayload, String> {
    let Some((cat_label, prefix)) = category_meta(input.category.trim()) else {
        return Err("Catégorie invalide.".to_string());
    };
    let sev = input.severity.trim();
    if !matches!(sev, "P0" | "P1" | "P2") {
        return Err("Gravité invalide (attendu : P0, P1 ou P2).".to_string());
    }
    let title = validate_clean_text(&input.title, 3, 120, "Le titre")?;
    let symptom = validate_clean_text(&input.symptom, 3, 500, "La description")?;
    let tech_ref = if input.tech_ref.trim().is_empty() {
        "À investiguer".to_string()
    } else {
        validate_clean_text(&input.tech_ref, 1, 160, "Le repère technique")?
    };

    let mut reg = read_bug_registry(bot_root);
    let max_num = reg
        .bugs
        .iter()
        .filter_map(|b| {
            b.id.strip_prefix(&format!("{prefix}-"))
                .and_then(|n| n.parse::<u32>().ok())
        })
        .max()
        .unwrap_or(0);
    let next_id = format!("{prefix}-{:02}", max_num + 1);
    let (full_ts, short_ts) = format_utc_now();

    reg.bugs.insert(
        0,
        BugEntry {
            id: next_id,
            category: input.category.trim().to_string(),
            category_label: cat_label.to_string(),
            status: "open".to_string(),
            severity: sev.to_string(),
            title,
            symptom,
            occurrences: 1,
            last_seen: short_ts,
            fix_summary: "En attente d'investigation.".to_string(),
            tech_ref,
        },
    );
    reg.updated_at = full_ts;
    write_bug_registry(bot_root, &reg)?;
    reg.source = "live".to_string();
    Ok(reg)
}

pub fn start_bug_watcher(app: AppHandle, config: Arc<Mutex<BotConfig>>) {
    thread::spawn(move || {
        let mut last_sig: Option<(PathBuf, Option<SystemTime>, u64)> = None;
        loop {
            thread::sleep(Duration::from_millis(1500));
            let bot_root = match config.lock() {
                Ok(g) => PathBuf::from(&g.bot_root),
                Err(_) => continue,
            };
            let path = registry_path(&bot_root);
            let sig = match fs::metadata(&path) {
                Ok(meta) => Some((path.clone(), meta.modified().ok(), meta.len())),
                Err(_) => None,
            };
            if let Some(cur) = sig {
                let changed = match &last_sig {
                    None => false, // initial baseline; frontend loads on mount
                    Some(prev) => prev != &cur,
                };
                last_sig = Some(cur);
                if changed {
                    let payload = read_bug_registry(&bot_root);
                    let _ = app.emit("bugs:updated", &payload);
                }
            }
        }
    });
}
