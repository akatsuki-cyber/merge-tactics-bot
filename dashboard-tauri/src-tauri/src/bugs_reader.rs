use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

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
}

pub fn read_bug_registry(bot_root: &Path) -> BugRegistryPayload {
    let live_path = bot_root.join("data").join("bugs_registry.json");
    if let Ok(raw) = fs::read_to_string(&live_path) {
        if let Ok(parsed) = serde_json::from_str::<BugRegistryPayload>(&raw) {
            return parsed;
        }
    }
    serde_json::from_str::<BugRegistryPayload>(EMBEDDED_REGISTRY).unwrap_or(BugRegistryPayload {
        updated_at: String::new(),
        bugs: Vec::new(),
        sessions: Vec::new(),
    })
}
