//! Monte-Carlo Shop Lookahead engine (`"cmd": "lookahead"` in `fastfight --daemon`).
//!
//! Plays out top-K candidate shop purchases (plus STOP) to the end of the shopping
//! phase across N Common-Random-Number (CRN) random shop rollouts drawn from the
//! exact shared pool, returning the mean end-of-deploy team value per option.
//! Mirrors `core/bellman_search.py::simulate_shop_lookahead_py` 1:1.

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::data::{trait_step, troop_spec};

#[derive(Clone, Debug, Deserialize)]
pub struct LookaheadCandidate {
    pub troop: String,
    pub cost: i32,
    #[serde(default)]
    pub tag: String,
}

#[derive(Clone, Debug, Deserialize)]
pub struct LookaheadRequest {
    pub copies: HashMap<String, i32>,
    pub pool: HashMap<String, i32>,
    pub candidates: Vec<LookaheadCandidate>,
    pub elixir: i32,
    pub team_cap: usize,
    #[serde(default = "default_ruler")]
    pub ruler: String,
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default = "default_seed")]
    pub seed: u64,
    #[serde(default)]
    pub sell_next_round_elixir: i32,
    #[serde(default)]
    pub merge_elixir_active: bool,
}

fn default_ruler() -> String {
    "royale_king".to_string()
}
fn default_samples() -> usize {
    128
}
fn default_max_steps() -> usize {
    6
}
fn default_seed() -> u64 {
    20261224
}

#[derive(Clone, Debug, Serialize)]
pub struct LookaheadResponse {
    pub best_index: i32,
    pub stop_value: f64,
    pub option_values: Vec<f64>,
    pub samples: usize,
}

#[derive(Clone, Copy)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

fn troop_cost(name: &str) -> i32 {
    match name {
        "archer" | "barbarian" | "bomber" | "firecracker" | "goblin" | "knight" | "spear_goblin" => 2,
        "dart_goblin" | "dark_prince" | "executioner" | "giant_skeleton" | "goblin_demolisher"
        | "magic_archer" | "musketeer" | "pekka" | "royal_ghost" | "valkyrie" => 3,
        "bandit" | "giant" | "goblin_machine" | "mega_knight" | "mini_pekka" | "princess"
        | "royal_giant" | "witch" => 4,
        "archer_queen" | "boss_bandit" | "golden_knight" | "skeleton_king" => 5,
        _ => 3,
    }
}

fn star_from_copies(c: i32) -> i32 {
    if c >= 8 {
        4
    } else if c >= 4 {
        3
    } else if c >= 2 {
        2
    } else {
        1
    }
}

fn sell_val(name: &str, star: i32) -> i32 {
    let cost = troop_cost(name);
    let copies = match star {
        4 => 8,
        3 => 4,
        2 => 2,
        _ => 1,
    };
    let mut base = (cost * copies - 1).max(1);
    if name == "spear_goblin" {
        base += copies;
    }
    base
}

fn evaluate_roster(copies: &HashMap<String, i32>, elixir: i32, team_cap: usize) -> f64 {
    let mut units: Vec<(f64, &str, i32)> = Vec::with_capacity(copies.len());
    for (nm, &cnt) in copies {
        if cnt <= 0 {
            continue;
        }
        let st = star_from_copies(cnt);
        let cost = troop_cost(nm) as f64;
        let star_mult = match st {
            4 => 14.5,
            3 => 7.2,
            2 => 3.1,
            _ => 1.0,
        };
        let pwr = (1.6 + 0.55 * cost) * star_mult;
        units.push((pwr, nm.as_str(), st));
    }
    units.sort_by(|a, b| b.0.total_cmp(&a.0));
    let cap = team_cap.max(1).min(units.len());

    let mut board_val = 0.0;
    let mut tr_counts: HashMap<&str, i32> = HashMap::new();
    for &(pwr, nm, _) in &units[..cap] {
        board_val += pwr;
        for &tr in troop_spec(nm).traits {
            *tr_counts.entry(tr).or_insert(0) += 1;
        }
    }
    // Bench pair potential (copies == 3 or 1 toward next star)
    let mut bench_val = 0.0;
    for (nm, &cnt) in copies {
        if cnt == 3 {
            bench_val += 1.4 + 0.3 * (troop_cost(nm) as f64);
        } else if cnt == 7 {
            bench_val += 2.8 + 0.4 * (troop_cost(nm) as f64);
        }
    }
    let mut syn_val = 0.0;
    for &c in tr_counts.values() {
        syn_val += match trait_step(c) {
            3 => 14.0,
            2 => 7.0,
            1 => 2.6,
            _ => 0.0,
        };
    }
    // Diminishing value of banked elixir
    let elx_val = (elixir.max(0) as f64).min(18.0) * 0.95;
    board_val + syn_val + bench_val + elx_val
}

fn apply_buy(
    copies: &mut HashMap<String, i32>,
    pool: &mut HashMap<String, i32>,
    elixir: &mut i32,
    troop: &str,
    cost: i32,
    tag: &str,
    ruler: &str,
    merge_elixir_active: bool,
    sell_next_round_elixir: i32,
) {
    let prev = *copies.get(troop).unwrap_or(&0);
    *elixir = (*elixir - cost).max(0);
    if let Some(rem) = pool.get_mut(troop) {
        if *rem > 0 {
            *rem -= 1;
        }
    }
    let nxt = prev + 1;
    copies.insert(troop.to_string(), nxt);
    if matches!(prev, 1 | 3 | 7) {
        *elixir += 1;
        if ruler == "spirit_empress" || ruler == "empress" {
            *elixir += 1;
        }
        if merge_elixir_active {
            *elixir += 1;
        }
    }
    if matches!(tag, "cycle" | "spear_cycle" | "spear_merge" | "merge_sell") {
        let st = star_from_copies(nxt);
        *elixir += sell_val(troop, st) + sell_next_round_elixir;
        if let Some(rem) = pool.get_mut(troop) {
            *rem += nxt;
        }
        copies.remove(troop);
    }
}

fn draw_shop(pool: &HashMap<String, i32>, names: &[String], rng: &mut SplitMix64) -> Vec<String> {
    let mut avail: Vec<&str> = Vec::with_capacity(names.len());
    for nm in names {
        if *pool.get(nm).unwrap_or(&0) > 0 {
            avail.push(nm.as_str());
        }
    }
    let mut shop = Vec::with_capacity(3);
    for _ in 0..3 {
        if avail.is_empty() {
            break;
        }
        let idx = (rng.next_u64() as usize) % avail.len();
        shop.push(avail.swap_remove(idx).to_string());
    }
    shop
}

pub fn run_shop_lookahead(req: &LookaheadRequest) -> LookaheadResponse {
    let stop_val = evaluate_roster(&req.copies, req.elixir, req.team_cap);
    if req.candidates.is_empty() || req.samples == 0 {
        return LookaheadResponse {
            best_index: -1,
            stop_value: stop_val,
            option_values: vec![],
            samples: 0,
        };
    }

    let mut pool_names: Vec<String> = req.pool.keys().cloned().collect();
    pool_names.sort();

    let mut option_values = vec![0.0f64; req.candidates.len()];
    let n = req.samples.max(1);

    for (ci, cand) in req.candidates.iter().enumerate() {
        let mut sum = 0.0;
        for s_idx in 0..n {
            let mut rng = SplitMix64::new(
                req.seed
                    .wrapping_add((s_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let mut copies = req.copies.clone();
            let mut pool = req.pool.clone();
            let mut elx = req.elixir;

            apply_buy(
                &mut copies,
                &mut pool,
                &mut elx,
                &cand.troop,
                cand.cost,
                &cand.tag,
                &req.ruler,
                req.merge_elixir_active,
                req.sell_next_round_elixir,
            );

            // Greedy rollout to end of shopping phase
            for _ in 0..req.max_steps {
                if elx < 2 {
                    break;
                }
                let shop = draw_shop(&pool, &pool_names, &mut rng);
                if shop.is_empty() {
                    break;
                }
                let cur_val = evaluate_roster(&copies, elx, req.team_cap);
                let mut best_v = cur_val;
                let mut best_pick: Option<(String, i32, &str)> = None;
                for nm in &shop {
                    let c = troop_cost(nm);
                    if c > elx {
                        continue;
                    }
                    let tag = if nm == "spear_goblin" {
                        if *copies.get(nm).unwrap_or(&0) == 1 {
                            "spear_merge"
                        } else {
                            "spear_cycle"
                        }
                    } else if copies.contains_key(nm) {
                        "merge"
                    } else {
                        "buy"
                    };
                    let mut c_try = copies.clone();
                    let mut p_try = pool.clone();
                    let mut e_try = elx;
                    apply_buy(
                        &mut c_try,
                        &mut p_try,
                        &mut e_try,
                        nm,
                        c,
                        tag,
                        &req.ruler,
                        req.merge_elixir_active,
                        req.sell_next_round_elixir,
                    );
                    let v = evaluate_roster(&c_try, e_try, req.team_cap);
                    if v > best_v {
                        best_v = v;
                        best_pick = Some((nm.clone(), c, tag));
                    }
                }
                match best_pick {
                    Some((nm, c, tag)) => {
                        apply_buy(
                            &mut copies,
                            &mut pool,
                            &mut elx,
                            &nm,
                            c,
                            tag,
                            &req.ruler,
                            req.merge_elixir_active,
                            req.sell_next_round_elixir,
                        );
                    }
                    None => break,
                }
            }
            sum += evaluate_roster(&copies, elx, req.team_cap);
        }
        option_values[ci] = sum / (n as f64);
    }

    let mut best_idx: i32 = -1;
    let mut best_val = stop_val;
    for (i, &v) in option_values.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i as i32;
        }
    }

    LookaheadResponse {
        best_index: best_idx,
        stop_value: (stop_val * 1000.0).round() / 1000.0,
        option_values: option_values
            .into_iter()
            .map(|v| (v * 1000.0).round() / 1000.0)
            .collect(),
        samples: n,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookahead_prefers_3star_completion() {
        let mut copies = HashMap::new();
        copies.insert("musketeer".to_string(), 3);
        copies.insert("knight".to_string(), 2);
        let mut pool = HashMap::new();
        pool.insert("musketeer".to_string(), 3);
        pool.insert("knight".to_string(), 4);
        pool.insert("archer".to_string(), 6);
        let req = LookaheadRequest {
            copies,
            pool,
            candidates: vec![
                LookaheadCandidate { troop: "archer".into(), cost: 2, tag: "buy".into() },
                LookaheadCandidate { troop: "musketeer".into(), cost: 3, tag: "merge".into() },
            ],
            elixir: 4,
            team_cap: 4,
            ruler: "royale_king".into(),
            samples: 32,
            max_steps: 4,
            seed: 42,
            sell_next_round_elixir: 0,
            merge_elixir_active: false,
        };
        let resp = run_shop_lookahead(&req);
        assert_eq!(resp.best_index, 1);
        assert!(resp.option_values[1] > resp.option_values[0]);
    }
}
