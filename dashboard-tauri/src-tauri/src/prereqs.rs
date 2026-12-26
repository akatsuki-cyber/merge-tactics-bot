use serde::Serialize;
use std::path::Path;
use std::process::Command;

use crate::config_store::resolve_python_exe;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

const CR_PACKAGE: &str = "com.supercell.clashroyale";

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct PrereqItem {
    pub id: String,
    pub label: String,
    pub ok: bool,
    pub optional: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct DeviceInfo {
    pub serial: String,
    pub state: String,
    pub model: String,
    pub is_emulator: bool,
    pub battery_pct: Option<u8>,
    pub temp_c: Option<f32>,
}

fn run_hidden(program: &str, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).to_string())
}

fn run_hidden_path(program: &Path, args: &[&str]) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd.output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&out.stdout).to_string())
}

fn validate_wifi_endpoint(addr: &str) -> Result<String, String> {
    let trimmed = addr.trim();
    if trimmed.is_empty()
        || trimmed.len() > 64
        || !trimmed.contains(':')
        || !trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | ':' | '-'))
    {
        return Err("Adresse invalide (format attendu : 192.168.1.42:5555).".to_string());
    }
    Ok(trimmed.to_string())
}

pub fn adb_wifi_connect(address: &str) -> Result<String, String> {
    let clean = validate_wifi_endpoint(address)?;
    let mut cmd = Command::new("adb");
    cmd.args(["connect", &clean]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd
        .output()
        .map_err(|e| format!("Impossible d'exécuter adb : {e}"))?;
    let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if out.status.success() && !msg.to_lowercase().contains("cannot connect") && !msg.to_lowercase().contains("failed") {
        Ok(if msg.is_empty() {
            format!("Connecté en Wi-Fi à {clean}")
        } else {
            msg
        })
    } else {
        Err(if !err.is_empty() { err } else if !msg.is_empty() { msg } else { format!("Connexion impossible à {clean}") })
    }
}

pub fn adb_wifi_pair(address: &str, code: &str) -> Result<String, String> {
    let clean_addr = validate_wifi_endpoint(address)?;
    let clean_code = code.trim();
    if clean_code.len() != 6 || !clean_code.chars().all(|c| c.is_ascii_digit()) {
        return Err("Le code d'association Wi-Fi doit contenir exactement 6 chiffres.".to_string());
    }
    let mut cmd = Command::new("adb");
    cmd.args(["pair", &clean_addr, clean_code]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd
        .output()
        .map_err(|e| format!("Impossible d'exécuter adb pair : {e}"))?;
    let msg = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if out.status.success() && !msg.to_lowercase().contains("failed") {
        Ok(if msg.is_empty() {
            format!("Appareil associé ({clean_addr}). Tu peux maintenant te connecter.")
        } else {
            msg
        })
    } else {
        Err(if !err.is_empty() { err } else if !msg.is_empty() { msg } else { "Association Wi-Fi refusée.".to_string() })
    }
}

pub fn launch_clash_royale(serial: Option<&str>) -> Result<String, String> {
    let mut cmd = Command::new("adb");
    if let Some(s) = serial.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.args(["-s", s]);
    }
    cmd.args([
        "shell",
        "monkey",
        "-p",
        CR_PACKAGE,
        "-c",
        "android.intent.category.LAUNCHER",
        "1",
    ]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd
        .output()
        .map_err(|e| format!("Impossible de lancer Clash Royale via ADB : {e}"))?;
    if out.status.success() {
        Ok("Clash Royale lancé sur l'appareil.".to_string())
    } else {
        let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
        Err(format!("Échec lancement Clash Royale : {err}"))
    }
}

pub(crate) fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(((input.len() + 2) / 3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 63) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 63) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

pub fn capture_test_frame_data_url(serial: Option<&str>) -> Result<String, String> {
    let mut cmd = Command::new("adb");
    if let Some(s) = serial.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.args(["-s", s]);
    }
    cmd.args(["exec-out", "screencap", "-p"]);
    #[cfg(target_os = "windows")]
    cmd.creation_flags(CREATE_NO_WINDOW);
    let out = cmd
        .output()
        .map_err(|e| format!("Capture écran ADB impossible : {e}"))?;
    if !out.status.success() || out.stdout.len() < 8 || &out.stdout[..4] != b"\x89PNG" {
        return Err("Capture écran invalide — vérifie que l'appareil est déverrouillé et autorisé.".to_string());
    }
    Ok(format!("data:image/png;base64,{}", encode_base64(&out.stdout)))
}

fn query_battery_health(serial: &str) -> (Option<u8>, Option<f32>) {
    let Some(out) = run_hidden("adb", &["-s", serial, "shell", "dumpsys", "battery"]) else {
        return (None, None);
    };
    let mut level: Option<u8> = None;
    let mut temp_c: Option<f32> = None;
    for line in out.lines() {
        let trimmed = line.trim();
        if let Some(v) = trimmed.strip_prefix("level:") {
            level = v.trim().parse::<u8>().ok();
        } else if let Some(v) = trimmed.strip_prefix("temperature:") {
            if let Ok(raw_tenths) = v.trim().parse::<i32>() {
                temp_c = Some((raw_tenths as f32) / 10.0);
            }
        }
    }
    (level, temp_c)
}

pub fn list_adb_devices() -> Option<Vec<DeviceInfo>> {
    let adb_out = run_hidden("adb", &["devices", "-l"])?;
    let mut devices = Vec::new();

    for line in adb_out.lines().skip(1) {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('*') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(serial) = parts.next() else {
            continue;
        };
        let Some(state) = parts.next() else {
            continue;
        };

        let mut model = String::new();
        for tok in parts {
            if let Some(m) = tok.strip_prefix("model:") {
                model = m.replace('_', " ");
                break;
            }
        }
        let is_emulator = serial.starts_with("127.0.0.1:")
            || serial.starts_with("emulator-")
            || serial.starts_with("localhost:");
        if model.is_empty() {
            model = if is_emulator {
                "Émulateur Android".to_string()
            } else {
                serial.to_string()
            };
        }

        let (battery_pct, temp_c) = if state == "device" {
            query_battery_health(serial)
        } else {
            (None, None)
        };

        devices.push(DeviceInfo {
            serial: serial.to_string(),
            state: state.to_string(),
            model,
            is_emulator,
            battery_pct,
            temp_c,
        });
    }

    Some(devices)
}

pub fn check_all(bot_root: &Path, preferred_serial: Option<&str>) -> (Vec<PrereqItem>, Vec<DeviceInfo>) {
    let mut items = Vec::new();

    let py = resolve_python_exe(bot_root);
    let is_venv = py.to_string_lossy().contains(".venv") || py.to_string_lossy().contains("venv");
    let py_exists = py.is_file() || run_hidden_path(&py, &["--version"]).is_some();
    let deps_ok = py_exists
        && run_hidden_path(&py, &["-c", "import numpy, cv2, av, onnxruntime"]).is_some();
    items.push(PrereqItem {
        id: "python".into(),
        label: "Python (.venv + libs)".into(),
        ok: deps_ok,
        optional: false,
        detail: if deps_ok && is_venv {
            "Environnement .venv prêt (numpy, cv2, av, onnxruntime)".into()
        } else if deps_ok {
            "Python système prêt (numpy, cv2, av, onnxruntime)".into()
        } else if py_exists {
            "Dépendances manquantes (numpy, opencv-python, av ou onnxruntime)".into()
        } else {
            "Interpréteur Python introuvable".into()
        },
    });

    let script_ok = bot_root.join("run_tablet.py").is_file();
    items.push(PrereqItem {
        id: "script".into(),
        label: "Script bot".into(),
        ok: script_ok,
        optional: false,
        detail: if script_ok {
            "run_tablet.py présent".into()
        } else {
            "run_tablet.py introuvable dans bot_root".into()
        },
    });

    let mut discovered_devices = Vec::new();
    match list_adb_devices() {
        Some(devs) => {
            discovered_devices = devs;
            let ready: Vec<&DeviceInfo> = discovered_devices
                .iter()
                .filter(|d| d.state == "device")
                .collect();
            let unauthorized: Vec<&DeviceInfo> = discovered_devices
                .iter()
                .filter(|d| d.state == "unauthorized")
                .collect();

            let active_dev = preferred_serial
                .and_then(|pref| ready.iter().copied().find(|d| d.serial == pref))
                .or_else(|| ready.first().copied());

            if let Some(dev) = active_dev {
                let mut health = Vec::new();
                if let Some(b) = dev.battery_pct {
                    health.push(format!("{b}%"));
                }
                if let Some(t) = dev.temp_c {
                    health.push(format!("{t:.0}°C"));
                }
                let health_str = if health.is_empty() {
                    String::new()
                } else {
                    format!(" ({})", health.join(" · "))
                };
                items.push(PrereqItem {
                    id: "adb".into(),
                    label: "ADB / Appareil Android".into(),
                    ok: true,
                    optional: false,
                    detail: format!("Connecté : {} [{}]{}", dev.model, dev.serial, health_str),
                });
            } else if let Some(unauth) = unauthorized.first() {
                items.push(PrereqItem {
                    id: "adb".into(),
                    label: "ADB / Appareil Android".into(),
                    ok: false,
                    optional: false,
                    detail: format!(
                        "Autorisation requise sur l'écran Android ({}) — coche « Toujours autoriser »",
                        unauth.serial
                    ),
                });
            } else {
                items.push(PrereqItem {
                    id: "adb".into(),
                    label: "ADB / Appareil Android".into(),
                    ok: false,
                    optional: false,
                    detail: "Aucun appareil Android détecté".into(),
                });
            }
        }
        None => {
            items.push(PrereqItem {
                id: "adb".into(),
                label: "ADB / Appareil Android".into(),
                ok: false,
                optional: false,
                detail: "adb introuvable dans le PATH".into(),
            });
        }
    }

    let scrcpy_ok = run_hidden("scrcpy", &["--version"]).is_some();
    items.push(PrereqItem {
        id: "scrcpy".into(),
        label: "scrcpy (flux H.264)".into(),
        ok: scrcpy_ok,
        optional: true,
        detail: if scrcpy_ok {
            "Actif (contrôle binaire rapide)".into()
        } else {
            "Absent (fallback ADB plus lent)".into()
        },
    });

    let ff_bin = bot_root.join("sim").join("bin").join("fastfight.exe");
    let ff_rel = bot_root
        .join("sim_fastfight")
        .join("target")
        .join("release")
        .join("fastfight.exe");
    let ff_ok = ff_bin.is_file() || ff_rel.is_file();
    items.push(PrereqItem {
        id: "fastfight".into(),
        label: "FastFight 2D Hex (Rust)".into(),
        ok: ff_ok,
        optional: true,
        detail: if ff_ok {
            "Moteur natif Rust actif (Nash 1v1 ~16 ms)".into()
        } else {
            "Absent (fallback Python 2D Hex actif)".into()
        },
    });

    let models_dir = bot_root.join("models");
    let spatial_ok = models_dir.join("spatial_surrogate.onnx").is_file();
    let vnet_ok = models_dir.join("tournament_value_net.npz").is_file();
    let policy_ok = models_dir.join("policy_net.npz").is_file();
    let crop_ok = models_dir.join("unit_crop_clf.onnx").is_file();
    let shop_ok = models_dir.join("shop_card_clf.onnx").is_file();
    let surr_ok = models_dir.join("combat_surrogate.npz").is_file();
    let present_count = [spatial_ok, vnet_ok, policy_ok, crop_ok, shop_ok, surr_ok]
        .iter()
        .filter(|&&v| v)
        .count();

    items.push(PrereqItem {
        id: "models".into(),
        label: "Modèles IA Stockfish (P1–P5)".into(),
        ok: (spatial_ok || surr_ok) && vnet_ok && crop_ok && shop_ok,
        optional: true,
        detail: format!(
            "{present_count}/6 actifs · Spatial:{} · VNet:{} · Policy:{} · Crop:{} · Shop:{} · Surr:{}",
            if spatial_ok { "OK" } else { "Non" },
            if vnet_ok { "OK" } else { "Non" },
            if policy_ok { "OK" } else { "Non" },
            if crop_ok { "OK" } else { "Non" },
            if shop_ok { "OK" } else { "Non" },
            if surr_ok { "OK" } else { "Non" },
        ),
    });

    (items, discovered_devices)
}
