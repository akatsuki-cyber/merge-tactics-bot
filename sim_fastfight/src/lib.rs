//! Shared 2D Hex Combat Engine library crate (`fastfight`) used by:
//! - `sim/bin/fastfight.exe` CLI & NDJSON batch daemon (Python / Stockfish P2–P5)
//! - `dashboard-tauri/` embedded Rust Combat Lab & Placement Optimizer (P2)

pub mod data;
pub mod engine;
pub mod lookahead;
