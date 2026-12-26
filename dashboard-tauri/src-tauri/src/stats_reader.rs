use serde::Serialize;
use std::fs;
use std::path::Path;
use std::process::Command;

use crate::config_store::resolve_python_exe;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, Serialize)]
pub struct MatchRecord {
    pub id: String,
    pub timestamp: String,
    pub place: u8,
    pub trophies: Option<i32>,
    pub modifier: String,
    pub round: String,
    pub duration_s: u32,
    pub stars_2plus: u32,
    pub stars_3: u32,
    pub synergies: Vec<String>,
}

fn extract_after<'a>(line: &'a str, key: &str) -> Option<&'a str> {
    let idx = line.find(key)?;
    let rest = &line[idx + key.len()..];
    let end = rest.find(" | ").unwrap_or(rest.len());
    Some(rest[..end].trim())
}

pub fn parse_summary_line(line: &str, idx: usize) -> Option<MatchRecord> {
    if !line.contains("ruler=") {
        return None;
    }
    let timestamp = if line.len() >= 19 && line.as_bytes().get(4) == Some(&b'-') {
        line[5..16].to_string()
    } else {
        "Live".to_string()
    };
    // Preserve interrupted matches as place=0 instead of silently dropping them
    let raw_place = extract_after(line, "place=")
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(0);
    let place = if (1..=4).contains(&raw_place) {
        raw_place
    } else {
        0
    };
    let trophies = extract_after(line, "trophies=").and_then(|s| s.parse::<i32>().ok());
    let modifier = extract_after(line, "mod=").unwrap_or("none").to_string();
    let duration_s = extract_after(line, "dur=")
        .and_then(|s| s.trim_end_matches('s').parse::<u32>().ok())
        .unwrap_or(0);

    let round = line
        .split(" | ")
        .find(|seg| seg.starts_with('R') && seg[1..].chars().all(|c| c.is_ascii_digit()))
        .unwrap_or("R?")
        .to_string();

    let mut stars_2plus = 0;
    let mut stars_3 = 0;
    if let Some(st_seg) = extract_after(line, "2*+=") {
        let mut parts = st_seg.split_whitespace();
        if let Some(p1) = parts.next() {
            stars_2plus = p1.parse::<u32>().unwrap_or(0);
        }
        if let Some(p2) = parts.next() {
            stars_3 = p2
                .trim_start_matches("3*=")
                .parse::<u32>()
                .unwrap_or(0);
        }
    }

    let mut synergies = Vec::new();
    if let Some(syn_seg) = extract_after(line, "syns=") {
        let trimmed = syn_seg.trim_matches(|c| c == '[' || c == ']');
        for tok in trimmed.split(',') {
            let clean = tok.trim().trim_matches('\'').trim_matches('"');
            if !clean.is_empty() && clean != "none" {
                synergies.push(clean.to_string());
            }
        }
    }

    Some(MatchRecord {
        id: format!("m-{idx}"),
        timestamp,
        place,
        trophies,
        modifier,
        round,
        duration_s,
        stars_2plus,
        stars_3,
        synergies,
    })
}

pub fn read_match_history(bot_root: &Path, limit: usize) -> Vec<MatchRecord> {
    let path = bot_root.join("logs").join("matches.log");
    let raw = match fs::read_to_string(&path) {
        Ok(s) => s,
        Err(_) => return Vec::new(),
    };
    let mut records: Vec<MatchRecord> = raw
        .lines()
        .enumerate()
        .filter_map(|(idx, line)| parse_summary_line(line, idx))
        .collect();
    if limit > 0 && records.len() > limit {
        records = records.split_off(records.len() - limit);
    }
    records.reverse();
    records
}

pub fn run_auto_audit_json(bot_root: &Path, last_matches: u32) -> Result<serde_json::Value, String> {
    if !(1..=50).contains(&last_matches) {
        return Err("last_matches doit être compris entre 1 et 50".into());
    }
    let py = resolve_python_exe(bot_root);
    let script = bot_root.join("utils").join("auto_audit.py");
    if !script.is_file() {
        return Err(format!("Script introuvable : {}", script.display()));
    }
    let mut cmd = Command::new(py);
    cmd.current_dir(bot_root)
        .arg("-u")
        .arg(script)
        .arg("--last")
        .arg(last_matches.to_string())
        .arg("--sync-bugs")
        .arg("--json");
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Échec exécution auto_audit.py : {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("auto_audit.py exit={} : {}", out.status, stderr.trim()));
    }
    serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("JSON auto_audit invalide : {e}"))
}

pub fn run_lab_replay_json(bot_root: &Path, args: &[String]) -> Result<serde_json::Value, String> {
    let py = resolve_python_exe(bot_root);
    let script = bot_root.join("utils").join("lab_replay.py");
    if !script.is_file() {
        return Err(format!("Script introuvable : {}", script.display()));
    }
    let mut cmd = Command::new(py);
    cmd.current_dir(bot_root).arg("-u").arg(script);
    for a in args {
        cmd.arg(a);
    }
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);

    let out = cmd
        .output()
        .map_err(|e| format!("Échec exécution lab_replay.py : {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr);
        return Err(format!("lab_replay.py exit={} : {}", out.status, stderr.trim()));
    }
    serde_json::from_slice(&out.stdout)
        .map_err(|e| format!("JSON lab_replay invalide : {e}"))
}
