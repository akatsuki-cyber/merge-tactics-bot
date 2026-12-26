use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::prereqs::encode_base64;

#[derive(Debug, Clone, Serialize)]
pub struct AutopsyMatchSummary {
    pub match_id: String,
    pub timestamp: String,
    pub modifier: String,
    pub ruler: String,
    pub final_place: Option<u32>,
    pub rounds_count: usize,
    pub hp_end: Option<i32>,
    pub has_flight_frames: bool,
    pub frame_count: usize,
    pub anomaly_total: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutopsyDecisionStep {
    pub elixir: i32,
    pub choice: Option<String>,
    pub tag: String,
    pub shop: Vec<(String, i32, bool)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutopsyRoundRecord {
    pub round: u32,
    pub ts: String,
    pub modifier: String,
    pub ruler: String,
    pub hp_start: Option<i32>,
    pub hp_end: Option<i32>,
    pub hp_delta: Option<i32>,
    pub result: String,
    pub elixir_peak: Option<i32>,
    pub elixir_end: Option<i32>,
    pub all_hps: Vec<i32>,
    pub active_synergies: Vec<String>,
    pub buys: Vec<String>,
    pub sells: Vec<String>,
    pub rewards_taken: Vec<String>,
    pub copies: HashMap<String, i32>,
    pub board_map: HashMap<String, String>,
    pub scout_intel: Value,
    pub decision_trace: Vec<AutopsyDecisionStep>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FlightFrameMeta {
    pub filename: String,
    pub round: u32,
    pub tag: String,
    pub elixir: Option<i32>,
    pub note: String,
    pub board_map: HashMap<String, String>,
    pub onnx_board: Vec<Value>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutopsyMatchDetail {
    pub match_id: String,
    pub modifier: String,
    pub ruler: String,
    pub final_place: Option<u32>,
    pub summary_line: String,
    pub anomaly_counts: HashMap<String, usize>,
    pub rounds: Vec<AutopsyRoundRecord>,
    pub frames: Vec<FlightFrameMeta>,
}

#[derive(Debug, Deserialize)]
struct FlightManifestRaw {
    #[serde(default)]
    final_place: Option<u32>,
    #[serde(default)]
    modifier: Option<String>,
    #[serde(default)]
    finished_at: Option<String>,
    #[serde(default)]
    hp_end: Option<i32>,
    #[serde(default)]
    summary: Option<String>,
    #[serde(default)]
    anomaly_counts: HashMap<String, usize>,
    #[serde(default)]
    frames: Vec<FlightManifestFrameRaw>,
}

#[derive(Debug, Deserialize)]
struct FlightManifestFrameRaw {
    #[serde(default)]
    path: String,
    #[serde(default)]
    round: u32,
    #[serde(default)]
    tag: String,
}

fn is_safe_token(tok: &str) -> bool {
    !tok.is_empty()
        && tok.len() <= 80
        && tok
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        && !tok.contains("..")
}

fn parse_round_value(v: &Value) -> Option<(String, AutopsyRoundRecord)> {
    let match_id = v.get("match_id")?.as_str()?.trim().to_string();
    if match_id.is_empty() || !is_safe_token(&match_id) {
        return None;
    }
    let round = v.get("round").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let ts = v
        .get("ts")
        .and_then(|x| x.as_str())
        .unwrap_or("")
        .to_string();
    let modifier = v
        .get("modifier")
        .and_then(|x| x.as_str())
        .unwrap_or("none")
        .to_string();
    let ruler = v
        .get("ruler")
        .and_then(|x| x.as_str())
        .unwrap_or("royale_king")
        .to_string();

    let hp_start = v.get("hp_start").and_then(|x| x.as_i64()).map(|n| n as i32);
    let hp_end = v.get("hp_end").and_then(|x| x.as_i64()).map(|n| n as i32);
    let hp_delta = v.get("hp_delta").and_then(|x| x.as_i64()).map(|n| n as i32);
    let result = v
        .get("result")
        .and_then(|x| x.as_str())
        .unwrap_or("unknown")
        .to_string();
    let elixir_peak = v.get("elixir_peak").and_then(|x| x.as_i64()).map(|n| n as i32);
    let elixir_end = v.get("elixir_end").and_then(|x| x.as_i64()).map(|n| n as i32);

    let all_hps: Vec<i32> = v
        .get("all_hps")
        .and_then(|x| x.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|e| e.as_i64().map(|n| n as i32))
                .collect()
        })
        .unwrap_or_default();

    let str_list = |key: &str| -> Vec<String> {
        v.get(key)
            .and_then(|x| x.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|e| e.as_str().map(str::to_string))
                    .collect()
            })
            .unwrap_or_default()
    };

    let mut copies = HashMap::new();
    if let Some(obj) = v.get("copies").and_then(|x| x.as_object()) {
        for (k, val) in obj {
            if let Some(cnt) = val.as_i64() {
                copies.insert(k.clone(), cnt as i32);
            }
        }
    }

    let mut board_map = HashMap::new();
    if let Some(obj) = v.get("board_map").and_then(|x| x.as_object()) {
        for (k, val) in obj {
            if let Some(nm) = val.as_str() {
                board_map.insert(k.clone(), nm.to_string());
            }
        }
    }

    let mut decision_trace = Vec::new();
    if let Some(arr) = v.get("decision_trace").and_then(|x| x.as_array()) {
        for step in arr {
            let elixir = step.get("elixir").and_then(|x| x.as_i64()).unwrap_or(0) as i32;
            let choice = step
                .get("choice")
                .and_then(|x| x.as_str())
                .map(str::to_string);
            let tag = step
                .get("tag")
                .and_then(|x| x.as_str())
                .unwrap_or("")
                .to_string();
            let mut shop = Vec::new();
            if let Some(sarr) = step.get("shop").and_then(|x| x.as_array()) {
                for card in sarr {
                    if let Some(ca) = card.as_array() {
                        if ca.len() >= 2 {
                            let cname = ca[0].as_str().unwrap_or("").to_string();
                            let ccost = ca[1].as_i64().unwrap_or(0) as i32;
                            let cmerge = ca.get(2).and_then(|b| b.as_bool()).unwrap_or(false);
                            if !cname.is_empty() {
                                shop.push((cname, ccost, cmerge));
                            }
                        }
                    }
                }
            }
            decision_trace.push(AutopsyDecisionStep {
                elixir,
                choice,
                tag,
                shop,
            });
        }
    }

    Some((
        match_id,
        AutopsyRoundRecord {
            round,
            ts,
            modifier,
            ruler,
            hp_start,
            hp_end,
            hp_delta,
            result,
            elixir_peak,
            elixir_end,
            all_hps,
            active_synergies: str_list("active_synergies"),
            buys: str_list("buys"),
            sells: str_list("sells"),
            rewards_taken: str_list("rewards_taken"),
            copies,
            board_map,
            scout_intel: v.get("scout_intel").cloned().unwrap_or(Value::Null),
            decision_trace,
        },
    ))
}

fn read_flight_manifest(bot_root: &Path, match_id: &str) -> Option<FlightManifestRaw> {
    let p = bot_root
        .join("logs")
        .join("flight_recorder")
        .join(match_id)
        .join("manifest.json");
    let raw = fs::read_to_string(p).ok()?;
    serde_json::from_str::<FlightManifestRaw>(&raw).ok()
}

pub fn list_autopsy_matches(bot_root: &Path, limit: usize) -> Vec<AutopsyMatchSummary> {
    let mut grouped: HashMap<String, Vec<AutopsyRoundRecord>> = HashMap::new();
    let rounds_path = bot_root.join("logs").join("rounds.jsonl");
    if let Ok(raw) = fs::read_to_string(&rounds_path) {
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
                if let Some((mid, rec)) = parse_round_value(&val) {
                    grouped.entry(mid).or_default().push(rec);
                }
            }
        }
    }

    // Also include flight_recorder folders even if rounds.jsonl was truncated
    let flight_dir = bot_root.join("logs").join("flight_recorder");
    if let Ok(entries) = fs::read_dir(&flight_dir) {
        for entry in entries.flatten() {
            if entry.path().is_dir() {
                let mid = entry.file_name().to_string_lossy().to_string();
                if is_safe_token(&mid) {
                    grouped.entry(mid).or_default();
                }
            }
        }
    }

    let mut out = Vec::new();
    for (mid, mut rounds) in grouped {
        rounds.sort_by_key(|r| r.round);
        let manifest = read_flight_manifest(bot_root, &mid);
        let first = rounds.first();
        let last = rounds.last();
        let ts = manifest
            .as_ref()
            .and_then(|m| m.finished_at.clone())
            .or_else(|| last.map(|r| r.ts.clone()))
            .unwrap_or_else(|| mid.clone());
        let modifier = manifest
            .as_ref()
            .and_then(|m| m.modifier.clone())
            .filter(|s| !s.is_empty())
            .or_else(|| first.map(|r| r.modifier.clone()))
            .unwrap_or_else(|| "none".to_string());
        let ruler = first
            .map(|r| r.ruler.clone())
            .unwrap_or_else(|| "royale_king".to_string());
        let frame_count = manifest.as_ref().map(|m| m.frames.len()).unwrap_or(0);
        let anomaly_total = manifest
            .as_ref()
            .map(|m| m.anomaly_counts.values().sum())
            .unwrap_or(0);
        let hp_end = manifest
            .as_ref()
            .and_then(|m| m.hp_end)
            .or_else(|| last.and_then(|r| r.hp_end));

        if rounds.is_empty() && frame_count == 0 {
            continue;
        }

        out.push(AutopsyMatchSummary {
            match_id: mid,
            timestamp: ts,
            modifier,
            ruler,
            final_place: manifest.as_ref().and_then(|m| m.final_place),
            rounds_count: rounds.len(),
            hp_end,
            has_flight_frames: frame_count > 0,
            frame_count,
            anomaly_total,
        });
    }

    out.sort_by(|a, b| b.match_id.cmp(&a.match_id));
    out.truncate(limit.clamp(1, 100));
    out
}

pub fn get_autopsy_match(bot_root: &Path, match_id: &str) -> Result<AutopsyMatchDetail, String> {
    if !is_safe_token(match_id) || match_id.contains('.') {
        return Err("Identifiant de match invalide.".to_string());
    }

    let mut rounds = Vec::new();
    let rounds_path = bot_root.join("logs").join("rounds.jsonl");
    if let Ok(raw) = fs::read_to_string(&rounds_path) {
        for line in raw.lines() {
            if !line.contains(match_id) {
                continue;
            }
            if let Ok(val) = serde_json::from_str::<Value>(line.trim()) {
                if let Some((mid, rec)) = parse_round_value(&val) {
                    if mid == match_id {
                        rounds.push(rec);
                    }
                }
            }
        }
    }
    rounds.sort_by_key(|r| r.round);

    let manifest = read_flight_manifest(bot_root, match_id);

    // Build per-filename overlay lookup from events.jsonl
    let mut overlay_by_file: HashMap<String, (Option<i32>, String, HashMap<String, String>, Vec<Value>)> =
        HashMap::new();
    let events_path = bot_root
        .join("logs")
        .join("flight_recorder")
        .join(match_id)
        .join("events.jsonl");
    if let Ok(raw_ev) = fs::read_to_string(&events_path) {
        for line in raw_ev.lines() {
            if let Ok(val) = serde_json::from_str::<Value>(line.trim()) {
                if val.get("kind").and_then(|k| k.as_str()) != Some("snapshot") {
                    continue;
                }
                if let Some(payload) = val.get("payload") {
                    let path_str = payload.get("path").and_then(|x| x.as_str()).unwrap_or("");
                    let fname = Path::new(path_str)
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_string();
                    if fname.is_empty() {
                        continue;
                    }
                    let elx = payload.get("elixir").and_then(|x| x.as_i64()).map(|n| n as i32);
                    let note = payload
                        .get("note")
                        .and_then(|x| x.as_str())
                        .unwrap_or("")
                        .to_string();
                    let mut bmap = HashMap::new();
                    if let Some(obj) = payload.get("board_map").and_then(|x| x.as_object()) {
                        for (k, v) in obj {
                            if let Some(s) = v.as_str() {
                                bmap.insert(k.clone(), s.to_string());
                            }
                        }
                    }
                    let onnx = payload
                        .get("onnx_board")
                        .and_then(|x| x.as_array())
                        .cloned()
                        .unwrap_or_default();
                    overlay_by_file.insert(fname, (elx, note, bmap, onnx));
                }
            }
        }
    }

    let mut frames = Vec::new();
    let mut seen_files: HashMap<String, bool> = HashMap::new();
    if let Some(ref m) = manifest {
        for f in &m.frames {
            let fname = Path::new(&f.path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            if fname.is_empty() || seen_files.contains_key(&fname) {
                continue;
            }
            seen_files.insert(fname.clone(), true);
            let (elixir, note, board_map, onnx_board) = overlay_by_file
                .get(&fname)
                .cloned()
                .unwrap_or_else(|| (None, String::new(), HashMap::new(), Vec::new()));
            frames.push(FlightFrameMeta {
                filename: fname,
                round: f.round,
                tag: f.tag.clone(),
                elixir,
                note,
                board_map,
                onnx_board,
            });
        }
    }

    let modifier = manifest
        .as_ref()
        .and_then(|m| m.modifier.clone())
        .or_else(|| rounds.first().map(|r| r.modifier.clone()))
        .unwrap_or_else(|| "none".to_string());
    let ruler = rounds
        .first()
        .map(|r| r.ruler.clone())
        .unwrap_or_else(|| "royale_king".to_string());

    Ok(AutopsyMatchDetail {
        match_id: match_id.to_string(),
        modifier,
        ruler,
        final_place: manifest.as_ref().and_then(|m| m.final_place),
        summary_line: manifest
            .as_ref()
            .and_then(|m| m.summary.clone())
            .unwrap_or_default(),
        anomaly_counts: manifest
            .map(|m| m.anomaly_counts)
            .unwrap_or_default(),
        rounds,
        frames,
    })
}

pub fn read_flight_frame_data_url(
    bot_root: &Path,
    match_id: &str,
    filename: &str,
) -> Result<String, String> {
    if !is_safe_token(match_id) || match_id.contains('.') {
        return Err("Identifiant de match invalide.".to_string());
    }
    if !is_safe_token(filename)
        || !(filename.ends_with(".jpg") || filename.ends_with(".jpeg") || filename.ends_with(".png"))
    {
        return Err("Nom de capture invalide.".to_string());
    }

    let full = bot_root
        .join("logs")
        .join("flight_recorder")
        .join(match_id)
        .join(filename);
    let bytes = fs::read(&full).map_err(|e| format!("Lecture capture impossible : {e}"))?;
    let mime = if filename.ends_with(".png") {
        "image/png"
    } else {
        "image/jpeg"
    };
    Ok(format!("data:{mime};base64,{}", encode_base64(&bytes)))
}
