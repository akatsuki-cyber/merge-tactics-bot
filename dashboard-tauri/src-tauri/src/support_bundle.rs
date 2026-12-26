use serde::Serialize;
use std::fs;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config_store::BotConfig;
use crate::prereqs::check_all;
use crate::stats_reader::{read_match_history, run_auto_audit_json};

#[derive(Debug, Clone, Serialize)]
pub struct SupportBundleResult {
    pub path: String,
    pub summary_text: String,
}

fn redact_user_paths(input: &str) -> String {
    let mut out = input.to_string();
    if let Ok(user) = std::env::var("USERNAME") {
        if !user.is_empty() {
            out = out.replace(&format!("\\Users\\{user}"), "\\Users\\<USER>");
            out = out.replace(&format!("/Users/{user}"), "/Users/<USER>");
        }
    }
    out
}

fn mask_serial(serial: &str) -> String {
    let chars: Vec<char> = serial.chars().collect();
    if chars.len() <= 4 {
        return "****".to_string();
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("****{tail}")
}

pub fn export_support_bundle(
    app_config_dir: &Path,
    bot_root: &Path,
    cfg: &BotConfig,
) -> Result<SupportBundleResult, String> {
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let preferred_base = bot_root.join("logs");
    let base_dir = if fs::create_dir_all(&preferred_base).is_ok() {
        preferred_base
    } else {
        let _ = fs::create_dir_all(app_config_dir);
        app_config_dir.to_path_buf()
    };

    let bundle_dir = base_dir.join(format!("support_bundle_{ts}"));
    fs::create_dir_all(&bundle_dir)
        .map_err(|e| format!("Création dossier diagnostic impossible : {e}"))?;

    // 1. Sanitized config
    let mut sanitized_cfg = cfg.clone();
    sanitized_cfg.bot_root = redact_user_paths(&sanitized_cfg.bot_root);
    sanitized_cfg.adb_serial = sanitized_cfg.adb_serial.as_deref().map(mask_serial);
    if let Ok(cfg_json) = serde_json::to_string_pretty(&sanitized_cfg) {
        let _ = fs::write(bundle_dir.join("config_sanitized.json"), cfg_json);
    }

    // 2. Prereqs + Devices (masked serials)
    let (prereqs, devices) = check_all(bot_root, cfg.adb_serial.as_deref());
    let history = read_match_history(bot_root, 10);

    // 3. Last 400 lines of logs/bot.log + optional logs/overnight_bot.log (redacted)
    let bot_log_path = bot_root.join("logs").join("bot.log");
    let mut error_lines = 0usize;
    if let Ok(raw_log) = fs::read_to_string(&bot_log_path) {
        let all_lines: Vec<&str> = raw_log.lines().collect();
        let start = all_lines.len().saturating_sub(400);
        let tail = all_lines[start..].join("\n");
        error_lines = all_lines[start..]
            .iter()
            .filter(|l| l.contains("ERROR") || l.contains("Traceback"))
            .count();
        let _ = fs::write(bundle_dir.join("bot_tail.log"), redact_user_paths(&tail));
    }

    let overnight_log_path = bot_root.join("logs").join("overnight_bot.log");
    let mut has_overnight_log = false;
    if let Ok(raw_ov) = fs::read_to_string(&overnight_log_path) {
        let all_lines: Vec<&str> = raw_ov.lines().collect();
        let start = all_lines.len().saturating_sub(400);
        let tail = all_lines[start..].join("\n");
        let _ = fs::write(
            bundle_dir.join("overnight_tail.log"),
            redact_user_paths(&tail),
        );
        has_overnight_log = true;
    }

    // 4. Optional Auto-Audit JSON (best-effort)
    let audit_status = match run_auto_audit_json(bot_root, 3) {
        Ok(val) => {
            if let Ok(pretty) = serde_json::to_string_pretty(&val) {
                let _ = fs::write(bundle_dir.join("auto_audit.json"), pretty);
            }
            "Inclus (3 derniers matchs)".to_string()
        }
        Err(_) => "Non disponible".to_string(),
    };

    // 5. Discord-ready concise summary
    let mut summary = String::new();
    summary.push_str("=== Merge Tactics Control — Diagnostic Anonymisé ===\n");
    summary.push_str(&format!(
        "Version: v1.0.0 | OS: {} | Mode: {}\n",
        std::env::consts::OS,
        if cfg.overnight_mode { "Session Nuit" } else { "Standard" }
    ));
    summary.push_str(&format!(
        "Stratégie: planner={} | transport={} | ruler={}\n",
        cfg.planner, cfg.transport, cfg.ruler
    ));
    summary.push_str("Prérequis:\n");
    for p in &prereqs {
        let clean_detail = redact_user_paths(&p.detail);
        summary.push_str(&format!(
            "  - [{}] {} : {}\n",
            if p.ok { "OK" } else { "KO" },
            p.label,
            clean_detail
        ));
    }
    summary.push_str(&format!("Appareils détectés: {}\n", devices.len()));
    for d in &devices {
        summary.push_str(&format!(
            "  - {} ({}) state={} batt={:?}% temp={:?}°C\n",
            d.model,
            mask_serial(&d.serial),
            d.state,
            d.battery_pct,
            d.temp_c
        ));
    }
    summary.push_str(&format!(
        "Historique récent: {} matchs | Erreurs bot.log (tail): {} | Log Nuit: {} | Auto-Audit: {}\n",
        history.len(),
        error_lines,
        if has_overnight_log { "Inclus" } else { "Absent" },
        audit_status
    ));

    let _ = fs::write(bundle_dir.join("summary.txt"), &summary);

    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("explorer")
            .arg(&bundle_dir)
            .spawn();
    }

    Ok(SupportBundleResult {
        path: bundle_dir.to_string_lossy().to_string(),
        summary_text: summary,
    })
}
