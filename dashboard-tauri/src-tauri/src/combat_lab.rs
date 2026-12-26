use std::collections::HashSet;
use std::time::Instant;

use fastfight::data::{troop_spec, Role};
use fastfight::engine::{simulate_combat, BattleInput, TeamInput, UnitInput};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize)]
pub struct CombatLabRequest {
    pub team_a: TeamInput,
    pub team_b: TeamInput,
    #[serde(default = "default_mod")]
    pub modifier: String,
    #[serde(default = "default_trials")]
    pub trials: usize,
    #[serde(default = "default_seed")]
    pub base_seed: u64,
}

fn default_mod() -> String {
    "none".to_string()
}

fn default_trials() -> usize {
    200
}

fn default_seed() -> u64 {
    1001
}

#[derive(Debug, Clone, Serialize)]
pub struct CombatLabResult {
    pub trials: usize,
    pub wins_a: usize,
    pub wins_b: usize,
    pub draws: usize,
    pub win_rate_a: f64,
    pub avg_hp_delta: f64,
    pub avg_damage_to_a: f64,
    pub avg_damage_to_b: f64,
    pub avg_survivors_a: f64,
    pub avg_survivors_b: f64,
    pub avg_goblin_elixir_a: f64,
    pub avg_duration_s: f64,
    /// 15-bin damage PMF for signed delta `d in -7..=+7` (index 7 = 0 draw)
    pub dmg_bins: Vec<usize>,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PlacementOptimizeResult {
    pub baseline_win_rate: f64,
    pub best_win_rate: f64,
    pub delta_win_rate: f64,
    pub best_units: Vec<UnitInput>,
    pub evaluated_layouts: usize,
    pub elapsed_ms: f64,
    pub summary: String,
}

fn sanitize_team(team: &TeamInput) -> TeamInput {
    let mut t = team.clone();
    t.units.truncate(8);
    for u in &mut t.units {
        u.star = u.star.clamp(1, 4);
        if let Some(r) = u.row {
            u.row = Some(r.min(3));
        }
        if let Some(c) = u.col {
            u.col = Some(c.min(4));
        }
    }
    t
}

pub fn run_combat_simulation(req: &CombatLabRequest) -> Result<CombatLabResult, String> {
    if req.team_a.units.is_empty() || req.team_b.units.is_empty() {
        return Err("Place au moins une unité dans chaque équipe pour simuler.".to_string());
    }
    let trials = req.trials.clamp(1, 1000);
    let team_a = sanitize_team(&req.team_a);
    let team_b = sanitize_team(&req.team_b);
    let modifier = req.modifier.clone();

    let t0 = Instant::now();
    let mut wins_a = 0usize;
    let mut wins_b = 0usize;
    let mut draws = 0usize;
    let mut sum_dmg_a = 0usize;
    let mut sum_dmg_b = 0usize;
    let mut sum_surv_a = 0usize;
    let mut sum_surv_b = 0usize;
    let mut sum_gob_a = 0usize;
    let mut sum_dur = 0.0f64;
    let mut dmg_bins = vec![0usize; 15];

    for i in 0..trials {
        let out = simulate_combat(&BattleInput {
            team_a: team_a.clone(),
            team_b: team_b.clone(),
            modifier: modifier.clone(),
            seed: req.base_seed.wrapping_add(i as u64),
            ability_time_scale: 1.0,
        });
        match out.winner.as_str() {
            "A" => wins_a += 1,
            "B" => wins_b += 1,
            _ => draws += 1,
        }
        sum_dmg_a += out.damage_to_a;
        sum_dmg_b += out.damage_to_b;
        sum_surv_a += out.survivors_a;
        sum_surv_b += out.survivors_b;
        sum_gob_a += out.goblin_elixir_a;
        sum_dur += out.duration_s;

        let signed = (out.damage_to_b as i32) - (out.damage_to_a as i32);
        let bin = (signed.clamp(-7, 7) + 7) as usize;
        dmg_bins[bin] += 1;
    }

    let n = trials as f64;
    let win_rate_a = ((wins_a as f64) + 0.5 * (draws as f64)) / n;
    let avg_dmg_a = (sum_dmg_a as f64) / n;
    let avg_dmg_b = (sum_dmg_b as f64) / n;

    Ok(CombatLabResult {
        trials,
        wins_a,
        wins_b,
        draws,
        win_rate_a: (win_rate_a * 10000.0).round() / 10000.0,
        avg_hp_delta: ((avg_dmg_b - avg_dmg_a) * 100.0).round() / 100.0,
        avg_damage_to_a: (avg_dmg_a * 100.0).round() / 100.0,
        avg_damage_to_b: (avg_dmg_b * 100.0).round() / 100.0,
        avg_survivors_a: ((sum_surv_a as f64 / n) * 100.0).round() / 100.0,
        avg_survivors_b: ((sum_surv_b as f64 / n) * 100.0).round() / 100.0,
        avg_goblin_elixir_a: ((sum_gob_a as f64 / n) * 100.0).round() / 100.0,
        avg_duration_s: ((sum_dur / n) * 100.0).round() / 100.0,
        dmg_bins,
        elapsed_ms: ((t0.elapsed().as_secs_f64() * 1000.0) * 100.0).round() / 100.0,
    })
}

fn eval_layout_score(
    units: &[UnitInput],
    base_team_a: &TeamInput,
    team_b: &TeamInput,
    modifier: &str,
    trials: usize,
    base_seed: u64,
) -> (f64, f64) {
    let mut team_a = base_team_a.clone();
    team_a.units = units.to_vec();
    let mut wins = 0.0f64;
    let mut score_sum = 0.0f64;
    for i in 0..trials {
        let out = simulate_combat(&BattleInput {
            team_a: team_a.clone(),
            team_b: team_b.clone(),
            modifier: modifier.to_string(),
            seed: base_seed.wrapping_add(i as u64),
            ability_time_scale: 1.0,
        });
        if out.winner == "A" {
            wins += 1.0;
        } else if out.winner != "B" {
            wins += 0.5;
        }
        score_sum += out.score;
    }
    let n = trials.max(1) as f64;
    (wins / n, score_sum / n)
}

fn ensure_unique_coords(units: &[UnitInput]) -> Vec<UnitInput> {
    let mut used: HashSet<(usize, usize)> = HashSet::new();
    let mut out = Vec::with_capacity(units.len());
    for u in units {
        let mut nu = u.clone();
        let pref_r = nu.row.unwrap_or_else(|| match troop_spec(&nu.name).role {
            Role::Front => 0,
            Role::Mid => 1,
            Role::Back => 3,
        });
        let pref_c = nu.col.unwrap_or(2).min(4);
        let mut chosen = (pref_r.min(3), pref_c);
        if used.contains(&chosen) {
            'outer: for r in 0..4 {
                for c in 0..5 {
                    if !used.contains(&(r, c)) {
                        chosen = (r, c);
                        break 'outer;
                    }
                }
            }
        }
        used.insert(chosen);
        nu.row = Some(chosen.0);
        nu.col = Some(chosen.1);
        out.push(nu);
    }
    out
}

fn preferred_rows_for(name: &str) -> &'static [usize] {
    match troop_spec(name).role {
        Role::Front => &[0, 1],
        Role::Mid => &[0, 1, 2],
        Role::Back => &[3, 2],
    }
}

/// Fast local tactical placement optimizer running natively in Rust (`sim_fastfight`).
pub fn optimize_team_a_placement(req: &CombatLabRequest) -> Result<PlacementOptimizeResult, String> {
    if req.team_a.units.is_empty() || req.team_b.units.is_empty() {
        return Err("Place au moins une unité dans chaque équipe pour optimiser.".to_string());
    }
    let t0 = Instant::now();
    let team_a = sanitize_team(&req.team_a);
    let team_b = sanitize_team(&req.team_b);
    let base_units = ensure_unique_coords(&team_a.units);
    let eval_trials = req.trials.clamp(12, 60);

    let (base_wr, base_score) = eval_layout_score(
        &base_units,
        &team_a,
        &team_b,
        &req.modifier,
        eval_trials,
        req.base_seed,
    );

    let mut best_units = base_units.clone();
    let mut best_wr = base_wr;
    let mut best_score = base_score;
    let mut evaluated = 1usize;

    // 1. Global geometric transforms: Mirror-X, Flank-Left, Flank-Right, Role-Canonical
    let mut candidates: Vec<Vec<UnitInput>> = Vec::new();

    // Mirror-X
    let mirror: Vec<UnitInput> = base_units
        .iter()
        .map(|u| {
            let mut m = u.clone();
            m.col = Some(4 - m.col.unwrap_or(2).min(4));
            m
        })
        .collect();
    candidates.push(mirror);

    // Shift left & shift right
    for shift in [-1i32, 1i32] {
        let shifted: Vec<UnitInput> = base_units
            .iter()
            .map(|u| {
                let mut m = u.clone();
                let c = (m.col.unwrap_or(2) as i32 + shift).clamp(0, 4) as usize;
                m.col = Some(c);
                m
            })
            .collect();
        candidates.push(ensure_unique_coords(&shifted));
    }

    // Role-canonical spread (front on row 0, mid on row 1, back protected on row 3 corners)
    let mut role_canon = base_units.clone();
    let mut f_col = 1usize;
    let mut m_col = 0usize;
    let mut b_col = 0usize;
    let b_cols = [0usize, 4, 2, 1, 3];
    let f_cols = [2usize, 1, 3, 0, 4];
    for u in &mut role_canon {
        match troop_spec(&u.name).role {
            Role::Front => {
                u.row = Some(0);
                u.col = Some(f_cols[f_col % f_cols.len()]);
                f_col += 1;
            }
            Role::Mid => {
                u.row = Some(1);
                u.col = Some(f_cols[m_col % f_cols.len()]);
                m_col += 1;
            }
            Role::Back => {
                u.row = Some(3);
                u.col = Some(b_cols[b_col % b_cols.len()]);
                b_col += 1;
            }
        }
    }
    candidates.push(ensure_unique_coords(&role_canon));

    // Role-canonical mirrored
    let role_canon_mirror: Vec<UnitInput> = candidates
        .last()
        .unwrap()
        .iter()
        .map(|u| {
            let mut m = u.clone();
            m.col = Some(4 - m.col.unwrap_or(2).min(4));
            m
        })
        .collect();
    candidates.push(role_canon_mirror);

    // Pairwise unit swaps on current layout
    for i in 0..base_units.len() {
        for j in (i + 1)..base_units.len() {
            if candidates.len() >= 18 {
                break;
            }
            let mut sw = base_units.clone();
            let pos_i = (sw[i].row, sw[i].col);
            sw[i].row = sw[j].row;
            sw[i].col = sw[j].col;
            sw[j].row = pos_i.0;
            sw[j].col = pos_i.1;
            candidates.push(sw);
        }
    }

    for cand in &candidates {
        let (wr, sc) = eval_layout_score(
            cand,
            &team_a,
            &team_b,
            &req.modifier,
            eval_trials,
            req.base_seed,
        );
        evaluated += 1;
        if wr > best_wr + 1e-6 || ((wr - best_wr).abs() <= 1e-6 && sc > best_score + 1e-4) {
            best_wr = wr;
            best_score = sc;
            best_units = cand.clone();
        }
    }

    // 2. Greedy 1-unit coordinate hill-climb from the winning layout (bounded for instant UX)
    for idx in 0..best_units.len() {
        let occ: HashSet<(usize, usize)> = best_units
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != idx)
            .filter_map(|(_, u)| Some((u.row?, u.col?)))
            .collect();
        let rows = preferred_rows_for(&best_units[idx].name);
        let mut local_best = best_units.clone();
        let mut local_wr = best_wr;
        let mut local_sc = best_score;

        for &r in rows {
            for c in [0usize, 2, 4, 1, 3] {
                if occ.contains(&(r, c)) {
                    continue;
                }
                if best_units[idx].row == Some(r) && best_units[idx].col == Some(c) {
                    continue;
                }
                let mut trial_u = best_units.clone();
                trial_u[idx].row = Some(r);
                trial_u[idx].col = Some(c);
                let (wr, sc) = eval_layout_score(
                    &trial_u,
                    &team_a,
                    &team_b,
                    &req.modifier,
                    eval_trials,
                    req.base_seed,
                );
                evaluated += 1;
                if wr > local_wr + 1e-6 || ((wr - local_wr).abs() <= 1e-6 && sc > local_sc + 1e-4) {
                    local_wr = wr;
                    local_sc = sc;
                    local_best = trial_u;
                }
                if evaluated >= 48 {
                    break;
                }
            }
            if evaluated >= 48 {
                break;
            }
        }
        best_units = local_best;
        best_wr = local_wr;
        best_score = local_sc;
        if evaluated >= 48 {
            break;
        }
    }

    // Re-verify baseline & best on a larger confirmation sample (120 trials) for crisp accuracy
    let verify_n = 120usize;
    let (v_base, _) = eval_layout_score(
        &base_units,
        &team_a,
        &team_b,
        &req.modifier,
        verify_n,
        req.base_seed + 5000,
    );
    let (v_best, _) = eval_layout_score(
        &best_units,
        &team_a,
        &team_b,
        &req.modifier,
        verify_n,
        req.base_seed + 5000,
    );

    let (final_units, final_wr) = if v_best >= v_base {
        (best_units, v_best)
    } else {
        (base_units, v_base)
    };
    let delta = final_wr - v_base;
    let summary = if delta > 0.005 {
        format!(
            "Placement optimisé : +{:.1}% de victoire ({:.1}% → {:.1}%) sur {} layouts testés.",
            delta * 100.0,
            v_base * 100.0,
            final_wr * 100.0,
            evaluated
        )
    } else {
        format!(
            "Ton placement actuel est déjà proche de l'optimum ({:.1}% sur {} layouts testés).",
            v_base * 100.0,
            evaluated
        )
    };

    Ok(PlacementOptimizeResult {
        baseline_win_rate: (v_base * 10000.0).round() / 10000.0,
        best_win_rate: (final_wr * 10000.0).round() / 10000.0,
        delta_win_rate: (delta * 10000.0).round() / 10000.0,
        best_units: final_units,
        evaluated_layouts: evaluated,
        elapsed_ms: ((t0.elapsed().as_secs_f64() * 1000.0) * 100.0).round() / 100.0,
        summary,
    })
}
