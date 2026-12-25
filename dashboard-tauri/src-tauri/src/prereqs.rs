use serde::Serialize;
use std::path::Path;
use std::process::Command;

use crate::config_store::resolve_python_exe;

#[cfg(target_os = "windows")]
use std::os::windows::process::CommandExt;

#[cfg(target_os = "windows")]
const CREATE_NO_WINDOW: u32 = 0x08000000;

#[derive(Debug, Clone, Serialize)]
pub struct PrereqItem {
    pub id: String,
    pub label: String,
    pub ok: bool,
    pub optional: bool,
    pub detail: String,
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

pub fn check_all(bot_root: &Path) -> Vec<PrereqItem> {
    let mut items = Vec::new();

    let py = resolve_python_exe(bot_root);
    let py_ok = py.is_file() || run_hidden("python", &["--version"]).is_some();
    let is_venv = py.to_string_lossy().contains(".venv");
    items.push(PrereqItem {
        id: "python".into(),
        label: "Python (.venv)".into(),
        ok: py_ok,
        optional: false,
        detail: if is_venv {
            "Environnement .venv détecté".into()
        } else if py_ok {
            "Python système détecté".into()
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

    if let Some(adb_out) = run_hidden("adb", &["devices"]) {
        let devices: Vec<String> = adb_out
            .lines()
            .skip(1)
            .filter_map(|line| {
                let mut parts = line.split_whitespace();
                let serial = parts.next()?;
                let state = parts.next()?;
                if state == "device" {
                    Some(serial.to_string())
                } else {
                    None
                }
            })
            .collect();
        let ok = !devices.is_empty();
        items.push(PrereqItem {
            id: "adb".into(),
            label: "ADB / Tablette USB".into(),
            ok,
            optional: false,
            detail: if ok {
                format!("Connecté : {}", devices.join(", "))
            } else {
                "Aucun appareil Android détecté".into()
            },
        });
    } else {
        items.push(PrereqItem {
            id: "adb".into(),
            label: "ADB / Tablette USB".into(),
            ok: false,
            optional: false,
            detail: "adb introuvable dans le PATH".into(),
        });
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

    let crop_ok = bot_root.join("models").join("unit_crop_clf.onnx").is_file();
    let yolo_ok = bot_root.join("models").join("board_yolo.onnx").is_file();
    let surr_ok = bot_root.join("models").join("combat_surrogate.npz").is_file();
    items.push(PrereqItem {
        id: "models".into(),
        label: "Modèles IA (ONNX + Surrogate)".into(),
        ok: surr_ok && (crop_ok || yolo_ok),
        optional: true,
        detail: format!(
            "Surrogate: {} · Crop: {} · YOLO: {}",
            if surr_ok { "OK" } else { "Non" },
            if crop_ok { "OK" } else { "Non" },
            if yolo_ok { "OK" } else { "Non" },
        ),
    });

    items
}
