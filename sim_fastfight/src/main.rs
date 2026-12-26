//! FastFight CLI & persistent NDJSON batch daemon (`fastfight --daemon` | `--bench N`).

mod data;
mod engine;
mod lookahead;

use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::engine::{simulate_combat, BattleInput, BattleOutput, TeamInput, UnitInput};
use crate::lookahead::{run_shop_lookahead, LookaheadRequest};

const ENGINE_VERSION: u32 = 2;

#[derive(Deserialize)]
struct DaemonRequest {
    #[serde(default)]
    cmd: String,
    #[serde(default)]
    battles: Vec<BattleInput>,
    #[serde(default)]
    lookahead: Option<LookaheadRequest>,
}

#[derive(Serialize)]
struct DaemonResponse {
    results: Vec<BattleOutput>,
}

#[derive(Serialize)]
struct VersionResponse {
    version: u32,
    capabilities: Vec<&'static str>,
}

fn run_daemon() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<DaemonRequest>(trimmed) {
            Ok(req) => {
                if req.cmd == "quit" {
                    break;
                }
                if req.cmd == "version" {
                    let vresp = VersionResponse {
                        version: ENGINE_VERSION,
                        capabilities: vec!["combat_v2", "buildings", "tiles", "card_levels", "lookahead_v1"],
                    };
                    if let Ok(js) = serde_json::to_string(&vresp) {
                        let _ = writeln!(out, "{}", js);
                        let _ = out.flush();
                    }
                    continue;
                }
                if req.cmd == "lookahead" {
                    if let Some(lreq) = req.lookahead {
                        let lresp = run_shop_lookahead(&lreq);
                        if let Ok(js) = serde_json::to_string(&lresp) {
                            let _ = writeln!(out, "{}", js);
                            let _ = out.flush();
                        }
                    } else {
                        let _ = writeln!(out, "{{\"error\":\"missing lookahead payload\"}}");
                        let _ = out.flush();
                    }
                    continue;
                }
                let results: Vec<BattleOutput> =
                    req.battles.iter().map(simulate_combat).collect();
                let resp = DaemonResponse { results };
                if let Ok(js) = serde_json::to_string(&resp) {
                    let _ = writeln!(out, "{}", js);
                    let _ = out.flush();
                }
            }
            Err(err) => {
                let _ = writeln!(out, "{{\"error\":\"{}\"}}", err);
                let _ = out.flush();
            }
        }
    }
}

fn run_bench(n: usize) {
    let sample = BattleInput {
        team_a: TeamInput {
            units: vec![
                UnitInput { name: "knight".into(), star: 2, row: Some(0), col: Some(1), tile: None, card_level: None },
                UnitInput { name: "valkyrie".into(), star: 2, row: Some(0), col: Some(3), tile: None, card_level: None },
                UnitInput { name: "dark_prince".into(), star: 2, row: Some(1), col: Some(2), tile: None, card_level: None },
                UnitInput { name: "musketeer".into(), star: 3, row: Some(3), col: Some(0), tile: None, card_level: None },
                UnitInput { name: "magic_archer".into(), star: 2, row: Some(3), col: Some(4), tile: None, card_level: None },
                UnitInput { name: "archer_queen".into(), star: 2, row: Some(2), col: Some(2), tile: None, card_level: None },
            ],
            items: vec![serde_json::json!(["pekka_sword", 3])],
            extra_traits: HashMap::new(),
            ruler: "royale_king".into(),
            rounds_lost: 1,
            undead_kos: 0,
            num_dummies: 0,
            card_level: None,
            special_tiles: HashMap::new(),
        },
        team_b: TeamInput {
            units: vec![
                UnitInput { name: "mega_knight".into(), star: 2, row: Some(0), col: Some(2), tile: None, card_level: None },
                UnitInput { name: "giant".into(), star: 2, row: Some(0), col: Some(0), tile: None, card_level: None },
                UnitInput { name: "pekka".into(), star: 2, row: Some(1), col: Some(3), tile: None, card_level: None },
                UnitInput { name: "princess".into(), star: 2, row: Some(3), col: Some(4), tile: None, card_level: None },
                UnitInput { name: "firecracker".into(), star: 3, row: Some(3), col: Some(1), tile: None, card_level: None },
                UnitInput { name: "bandit".into(), star: 2, row: Some(1), col: Some(0), tile: None, card_level: None },
            ],
            items: vec![serde_json::json!(["maidens_shield", 0])],
            extra_traits: HashMap::new(),
            ruler: "barbarian_king".into(),
            rounds_lost: 2,
            undead_kos: 0,
            num_dummies: 0,
            card_level: None,
            special_tiles: HashMap::new(),
        },
        modifier: "bebida_monstruosa".into(),
        seed: 1,
        ability_time_scale: 1.0,
    };

    let t0 = Instant::now();
    let mut wins_a = 0usize;
    for i in 0..n {
        let mut b = sample.clone();
        b.seed = (i as u64) + 1;
        if simulate_combat(&b).winner == "A" {
            wins_a += 1;
        }
    }
    let dt_s = t0.elapsed().as_secs_f64();
    let us_per = (dt_s * 1_000_000.0) / (n.max(1) as f64);
    println!(
        "FASTFIGHT_BENCH n={} elapsed={:.4}s throughput={:.0} battles/s ({:.1} us/battle) wins_a={}",
        n,
        dt_s,
        (n as f64) / dt_s.max(1e-9),
        us_per,
        wins_a
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--daemon") {
        run_daemon();
        return;
    }
    if let Some(pos) = args.iter().position(|a| a == "--bench") {
        let n = args
            .get(pos + 1)
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(5000);
        run_bench(n);
        return;
    }
    // Single-shot JSON on stdin
    let mut buf = String::new();
    if io::Read::read_to_string(&mut io::stdin(), &mut buf).is_ok() && !buf.trim().is_empty() {
        if let Ok(inp) = serde_json::from_str::<BattleInput>(&buf) {
            let out = simulate_combat(&inp);
            if let Ok(js) = serde_json::to_string(&out) {
                println!("{}", js);
            }
        }
    }
}
