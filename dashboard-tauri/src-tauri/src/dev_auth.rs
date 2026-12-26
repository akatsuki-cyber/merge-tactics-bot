use pbkdf2::pbkdf2_hmac;
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use subtle::ConstantTimeEq;

const PBKDF2_ITERATIONS: u32 = 100_000;
const MIN_PW_LEN: usize = 4;
const MAX_PW_LEN: usize = 64;
const MAX_FAILED_ATTEMPTS: u32 = 5;
const LOCKOUT_SECS: u64 = 30;

// PBKDF2-HMAC-SHA256 (100 000 iterations) of initial default passphrase (never stored in plaintext)
const DEFAULT_SALT_HEX: &str = "4d54426f7453313244657653616c7431";
const DEFAULT_HASH_HEX: &str = "c3e9aea9bf993e78dcc310ebccfcc11c49cf8f6b8f8c9e4c3b24706bbf5acdde";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct StoredAuth {
    salt_hex: String,
    hash_hex: String,
    iterations: u32,
}

#[derive(Debug, Default)]
pub struct DevAuthState {
    pub unlocked: bool,
    failed_attempts: u32,
    locked_until: Option<Instant>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuthVerifyResult {
    pub ok: bool,
    pub locked_secs: u64,
    pub remaining_attempts: u32,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DevAuthStatus {
    pub unlocked: bool,
    pub is_custom_password: bool,
    pub locked_secs: u64,
}

fn app_auth_file_path(app_config_dir: &Path) -> PathBuf {
    app_config_dir.join("dev_auth.json")
}

fn legacy_auth_file_path(bot_root: &Path) -> PathBuf {
    bot_root.join("config").join("dev_auth.json")
}

fn bytes_to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{:02x}", b);
    }
    out
}

fn hex_to_bytes(hex: &str) -> Option<Vec<u8>> {
    let trimmed = hex.trim();
    if trimmed.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(trimmed.len() / 2);
    let bytes = trimmed.as_bytes();
    for i in (0..bytes.len()).step_by(2) {
        let pair = std::str::from_utf8(&bytes[i..i + 2]).ok()?;
        let val = u8::from_str_radix(pair, 16).ok()?;
        out.push(val);
    }
    Some(out)
}

fn validate_password_input(pw: &str) -> Result<(), String> {
    let char_count = pw.chars().count();
    if char_count < MIN_PW_LEN || char_count > MAX_PW_LEN {
        return Err(format!(
            "Le mot de passe doit contenir entre {MIN_PW_LEN} et {MAX_PW_LEN} caractères."
        ));
    }
    if pw.chars().any(|c| c.is_control()) {
        return Err("Caractères de contrôle non autorisés.".to_string());
    }
    Ok(())
}

fn parse_valid_auth(path: &Path) -> Option<StoredAuth> {
    let raw = fs::read_to_string(path).ok()?;
    let parsed = serde_json::from_str::<StoredAuth>(&raw).ok()?;
    if parsed.iterations >= 50_000
        && hex_to_bytes(&parsed.salt_hex).map(|v| v.len() >= 16).unwrap_or(false)
        && hex_to_bytes(&parsed.hash_hex).map(|v| v.len() == 32).unwrap_or(false)
    {
        return Some(parsed);
    }
    None
}

fn load_stored_auth(app_config_dir: &Path, bot_root: &Path) -> (StoredAuth, bool) {
    if let Some(parsed) = parse_valid_auth(&app_auth_file_path(app_config_dir)) {
        return (parsed, true);
    }
    if let Some(parsed) = parse_valid_auth(&legacy_auth_file_path(bot_root)) {
        return (parsed, true);
    }
    (
        StoredAuth {
            salt_hex: DEFAULT_SALT_HEX.to_string(),
            hash_hex: DEFAULT_HASH_HEX.to_string(),
            iterations: PBKDF2_ITERATIONS,
        },
        false,
    )
}

fn verify_against(pw: &str, stored: &StoredAuth) -> bool {
    let Some(salt) = hex_to_bytes(&stored.salt_hex) else {
        return false;
    };
    let Some(expected) = hex_to_bytes(&stored.hash_hex) else {
        return false;
    };
    if expected.len() != 32 {
        return false;
    }
    let mut derived = [0u8; 32];
    pbkdf2_hmac::<Sha256>(pw.as_bytes(), &salt, stored.iterations, &mut derived);
    bool::from(derived.ct_eq(expected.as_slice()))
}

impl DevAuthState {
    fn remaining_lock_secs(&mut self) -> u64 {
        if let Some(until) = self.locked_until {
            let now = Instant::now();
            if now < until {
                return (until - now).as_secs().max(1);
            }
            self.locked_until = None;
            self.failed_attempts = 0;
        }
        0
    }

    pub fn status(&mut self, app_config_dir: &Path, bot_root: &Path) -> DevAuthStatus {
        let locked_secs = self.remaining_lock_secs();
        let (_, is_custom) = load_stored_auth(app_config_dir, bot_root);
        DevAuthStatus {
            unlocked: self.unlocked,
            is_custom_password: is_custom,
            locked_secs,
        }
    }

    pub fn verify_and_unlock(
        &mut self,
        app_config_dir: &Path,
        bot_root: &Path,
        password: &str,
    ) -> AuthVerifyResult {
        let locked = self.remaining_lock_secs();
        if locked > 0 {
            return AuthVerifyResult {
                ok: false,
                locked_secs: locked,
                remaining_attempts: 0,
                message: format!("Trop de tentatives. Réessaie dans {locked} s."),
            };
        }

        if let Err(msg) = validate_password_input(password) {
            return AuthVerifyResult {
                ok: false,
                locked_secs: 0,
                remaining_attempts: MAX_FAILED_ATTEMPTS.saturating_sub(self.failed_attempts),
                message: msg,
            };
        }

        let (stored, _) = load_stored_auth(app_config_dir, bot_root);
        if verify_against(password, &stored) {
            self.unlocked = true;
            self.failed_attempts = 0;
            self.locked_until = None;
            return AuthVerifyResult {
                ok: true,
                locked_secs: 0,
                remaining_attempts: MAX_FAILED_ATTEMPTS,
                message: "Mode Développeur déverrouillé.".to_string(),
            };
        }

        self.failed_attempts = self.failed_attempts.saturating_add(1);
        if self.failed_attempts >= MAX_FAILED_ATTEMPTS {
            self.locked_until = Some(Instant::now() + Duration::from_secs(LOCKOUT_SECS));
            return AuthVerifyResult {
                ok: false,
                locked_secs: LOCKOUT_SECS,
                remaining_attempts: 0,
                message: format!(
                    "Mot de passe incorrect. Accès bloqué pendant {LOCKOUT_SECS} s."
                ),
            };
        }

        let remaining = MAX_FAILED_ATTEMPTS.saturating_sub(self.failed_attempts);
        AuthVerifyResult {
            ok: false,
            locked_secs: 0,
            remaining_attempts: remaining,
            message: format!("Mot de passe incorrect ({remaining} essai(s) restant(s))."),
        }
    }

    pub fn lock(&mut self) {
        self.unlocked = false;
    }

    pub fn change_password(
        &mut self,
        app_config_dir: &Path,
        bot_root: &Path,
        current_password: &str,
        new_password: &str,
    ) -> Result<String, String> {
        if !self.unlocked {
            return Err("Déverrouille d'abord le Mode Développeur.".to_string());
        }
        validate_password_input(current_password)?;
        validate_password_input(new_password)?;

        let (stored, _) = load_stored_auth(app_config_dir, bot_root);
        if !verify_against(current_password, &stored) {
            return Err("Le mot de passe actuel est incorrect.".to_string());
        }

        let mut salt = [0u8; 16];
        getrandom::getrandom(&mut salt)
            .map_err(|e| format!("Générateur aléatoire indisponible : {e}"))?;
        let mut derived = [0u8; 32];
        pbkdf2_hmac::<Sha256>(new_password.as_bytes(), &salt, PBKDF2_ITERATIONS, &mut derived);

        let next = StoredAuth {
            salt_hex: bytes_to_hex(&salt),
            hash_hex: bytes_to_hex(&derived),
            iterations: PBKDF2_ITERATIONS,
        };

        let path = app_auth_file_path(app_config_dir);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Création dossier config impossible : {e}"))?;
        }
        let json = serde_json::to_string_pretty(&next)
            .map_err(|e| format!("Sérialisation impossible : {e}"))?;
        fs::write(&path, &json).map_err(|e| format!("Sauvegarde impossible : {e}"))?;

        // Best-effort mirror to legacy path if bot_root is valid & writable
        if bot_root.join("run_tablet.py").is_file() {
            let legacy = legacy_auth_file_path(bot_root);
            if let Some(p) = legacy.parent() {
                let _ = fs::create_dir_all(p);
            }
            let _ = fs::write(&legacy, &json);
        }

        Ok("Mot de passe Mode Développeur mis à jour (hash PBKDF2-SHA256 salé).".to_string())
    }
}
