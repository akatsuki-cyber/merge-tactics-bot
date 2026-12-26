# Changelog

All notable milestones of **Merge Tactics Bot** are recorded here alongside GitHub's native commit history and contributor attribution.

> Upstream inspiration & initial CV/ADB scaffolding: [`AdriaGual/merge-tactics-bot`](https://github.com/AdriaGual/merge-tactics-bot).

---

## [0.5.0] — 2026-12-26 — Stockfish P1 → P4 (Vision, Rust 2D Hex, Spatial & Value Nets, Bellman & Nash 1v1)
*Author: [@akatsuki-cyber](https://github.com/akatsuki-cyber)*

### Added
- **P4 — Search, Markovian ICM & Game Theory**:
  - `core/icm.py`: exact Markovian 4-player ICM (`analyze_icm_markov`, `markov_icm_ev_from_dmg_dist`) with Ghost Round asymmetry, simultaneous-KO negative-HP overflow tie-breaking (`-1` beats `-3`), and 15-bin damage PMF integration (`0.43 ms`).
  - `core/pool_tracker.py`: Bayesian remaining-copy estimator (`bayesian_remaining_map`) and exact telescoping hypergeometric chance buckets (`grouped_chance_buckets`, zero Monte Carlo noise).
  - `core/bellman_search.py`: batched depth 2–3 Expectimax & Bellman Optimal Stopping engine (`BellmanExpectimaxEngine`, `< 1 ms`) backed by $V_\phi(s)$, wired conservatively into `ExpectimaxPlanner` (`HP ≥ 6`, CRN OOS `Top 2: 71.6% → 72.4%`).
  - `core/placement_solver.py` + `core/board_manager.py`: Regret-Matching+ / CFR+ zero-sum Nash 1v1 counter-placement (`solve_zero_sum_nash`, `solve_placement_nash_1v1`) evaluated on FastFight 2D Hex (`+9.6 pts` worst-case / `+9.5 pts` mean 2D win rate on 20 unseen adversarial matchups, `duality_gap = 0.00000`).
- **P3 — Neural Value & Spatial Surrogate Models**:
  - `core/spatial_surrogate.py`, `ml/train_p3_spatial_surrogate.py`, `models/spatial_surrogate.onnx` (`430.5 KB`): 4-head Set-Transformer (Self + Cross-Attention) over `(troop, ★, row, col, 12 bound items, ruler, modifier)` predicting `P(win)` + 15-bin damage PMF in `0.48 ms/matchup` (`83.83%` holdout acc, `Brier 0.1110`, `MAE 1.82 HP`).
  - `core/tournament_value_net.py`, `ml/train_p3_value_net.py`, `models/tournament_value_net.npz` (`60.6 KB`, `2.0 µs/state`): pure-NumPy Tournament Value Network $V_\phi(s) \to (P(\#1)..P(\#4))$ trained on `41,082` pre/post-deploy states with OOD-hardened normalization (`Top 2 Acc 72.0%` vs `62.3%` pure-HP ICM on `8,142` unseen holdout states).
- **P2 — Unified 2D Hex Engine (Python + Native Rust)**:
  - `sim/combat_2d.py` + `sim_fastfight/` Rust crate (`Cargo.toml`, `src/{data,engine,main}.rs` with `--daemon` NDJSON batch mode & `--bench`) + `sim/fastfight_bridge.py` + CI `.github/workflows/build-fastfight.yml` with cross-language parity tests.
  - `utils/calibrate_lab.py`: 3-engine Sim-to-Real calibration benchmark.
- **P1 — 0-Tap ONNX Vision, Transactional Execution & Offline Audit**:
  - `models/shop_card_clf.onnx` + `ml/train_shop_classifier.py`: `100.0%` SIFT agreement, `2.8×` faster mixed shop reads (`< 2 ms` full 3-card shop).
  - `models/unit_crop_clf.onnx` retrained on 3 zones + OOD `_background` (`models/crop_classes.json`): doubled live board coverage on unseen MP4 video (`26.3% → 51.6%`, full-res `60.0% → 76.2%`, `95.6%` OOD empty rejection).
  - `_verified_drag()` pixel-delta verification with auto retry, `fast_sell` swipe profile, rate-limited `scrcpy` H.264 auto-reconnect, `utils/audit_video.py` offline MP4 replay, and `bot.py --observe` read-only shadow mode.
- **Collaboration & CI**:
  - Added `CONTRIBUTING.md`, `CHANGELOG.md`, `.github/pull_request_template.md`, `.github/CODEOWNERS`, and upgraded `.github/workflows/tests.yml` to run the full `unittest discover` suite (`320+` tests).

---

## [0.4.0] — 2026-12-25 — Stockfish P0 Audit Fixes (`a7f8933`)
*Author: [@akatsuki-cyber](https://github.com/akatsuki-cyber)*

### Fixed
- Closed 4 copy-overcount paths (`VIS-04`), wired `allow_unowned_spawn` (`VIS-01`), dynamic `_team_cap` / `_max_distinct_troops` unlocking 7th troop under `+1 team_size` and `Elixir Loong`.
- Masked `ITEM_TRAY_RECT` overlap on `bench[0]`, synchronized 29 troops + `trait_dummy` in `placement_solver.py`, switched `combat_surrogate` meta bank to on-manifold k-medoids, preserved Hall of Fame `TurnSearchPlanner` in `self_play.py`.

---

## [0.3.0] — 2026-12-25 — Desktop Dashboard v1.0.0 & Execution Overhaul (`45d92fe` – `ed50130`)
*Author: [@akatsuki-cyber](https://github.com/akatsuki-cyber)*

### Added
- Native Windows desktop dashboard (`dashboard-tauri/`, Tauri v2 + React/TS + Rust IPC) with Player Mode, PBKDF2-protected Developer Mode, real cooperative `.pause`/`.stop` IPC, live `data/bugs_registry.json` hot-reload, and GitHub Actions `.exe` builds.
- `core/flight_recorder.py` async visual black box + `utils/auto_audit.py` deterministic invariant checker.
