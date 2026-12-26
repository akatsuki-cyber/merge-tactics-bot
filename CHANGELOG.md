# Changelog

All notable milestones of **Merge Tactics Bot** are recorded here alongside GitHub's native commit history and contributor attribution.

> Upstream inspiration & initial CV/ADB scaffolding: [`AdriaGual/merge-tactics-bot`](https://github.com/AdriaGual/merge-tactics-bot).

---

## [Unreleased] — Dashboard Desktop v2.0 (P2 Suite Produit + Labo Combat 2D Hex Visuel)

### Added
- **Labo Combat 2D Hex Natif (`sim_fastfight` lib + `combat_lab.rs` + `HexArenaBoard.tsx` + `VisualAssetPickers.tsx`)**:
  - Mutualisation du moteur Rust `sim_fastfight` en crate librairie (`sim_fastfight/src/lib.rs`) embarquée dans Tauri (0 câble, 200 duels 2D Hex en < 5 ms, optimiseur de placement multi-layouts natif).
  - Arène hexagonale authentique 8×5 à rangées décalées avec portraits officiels des cartes, étoiles, équipements attachés, portraits de Rulers et badges de synergies dynamiques animés.
  - Sélecteurs 100 % visuels (Troupes, Équipements, Synergies, Modificateurs) avec filtre de saison S1–S12, verrouillage grisé des éléments hors Saison 12 / non simulables, et 171 sprites WebP locaux (`utils/sync_lab_assets.py`, `466 Ko` total, 0 requête réseau au runtime).
  - Panneau de prédiction épuré grand public (verdict clair, jauge 2 camps, CTA « Optimiser mon placement » + détails techniques dépliables).
- **Autopsie des Décisions & Replay Studio (`autopsy_reader.rs` + `AutopsyView.tsx`)**:
  - Lecture native de `logs/rounds.jsonl` + `logs/flight_recorder/` avec trace des décisions shop par round, pont 1-clic « Tester ce round dans le Labo 2D », et Replay Visuel annoté par calque SVG ONNX.
- **AI Live Coach 0-Clic (`bot.py:observe()` + `bot_process.rs` + `CoachHudView.tsx`)**:
  - Mode observation 100 % lecture seule (`bot.py --observe`, sans `wm size` ni tap/swipe) avec resize RAM isolé `900×1600`, émission `[OBSERVE_JSON]` (`V_phi(s)` `expected_trophies` + conseil placement) et HUD flottant compact (`520×270`, épinglé au premier plan).
- **Feuille Récap & Carte Victoire PNG HD (`victoryCard.ts` + `SessionDigestModal.tsx`)**:
  - Génération 100 % locale sur Canvas HTML5 de cartes partageables `1200×630` PNG (Discord, X, TikTok).

---

## [1.5.0] — Dashboard Desktop v1.5 (P0 Reliability + P1 Client-Ready + Stockfish P5 Alignment)

### Added
- **Native Windows Desktop Ergonomics (`dashboard-tauri/`)**:
  - Windows System Tray (`tray-icon`) with quick controls (`Ouvrir`, `Pause/Reprendre`, `Arrêter`, `SOS Restaurer l'écran`, `Quitter`), `single-instance` guard, smart minimize-to-tray while a match is running, and global emergency shortcuts (`Ctrl+Alt+P` / `Ctrl+Alt+X`).
  - **Focus Pill Mini-HUD** (`430×62` always-on-top draggable bar) + **Theme Engine** (`dark` / `light` / `system` Apple Light & Dark) + **Live i18n UI** (`FR` / `EN` / `ES`).
  - **Devices & Wi-Fi ADB Hub** (`OnboardingModal`): USB/emulator multi-device picker with battery & temperature telemetry, Wi-Fi ADB connect/pair, 1-click Launch Clash Royale, live screen test capture, and all **7 Rulers** (`royale_king`, `spirit_empress`, `barbarian_king`, `elixir_loong`, `goblin_queen`, `dagger_duchess`, `standard`).
  - **Overnight Mode (`utils/overnight_runner.py` + UI)**: propagates all CLI flags (`--planner`, `--transport`, `--ruler`, `--no-search`, `--no-record`, `--no-collect`), tees live output to stdout + `logs/overnight_bot.log`, honors `logs/.stop`, restores `stay_on_while_plugged_in`, and enforces battery (`≥ 15%`), thermal (`≤ 43°C`) and duration (`≤ 6h`) guardrails.
  - **1-Click Anonymized Support Bundle (`support_bundle.rs`)**: exports redacted config, `bot_tail.log`, `overnight_tail.log`, `auto_audit.json`, and a Discord-ready summary (Windows usernames & ADB serials masked).
- **Stockfish P5 Prerequisite Alignment (`prereqs.rs`)**: verifies `onnxruntime`, `sim/bin/fastfight.exe`, and the 6 active P1–P5 models (`spatial_surrogate.onnx`, `tournament_value_net.npz`, `policy_net.npz`, `shop_card_clf.onnx`, `unit_crop_clf.onnx`, `combat_surrogate.npz`).

### Fixed
- **Live Telemetry (`config/logging_config.py`, `bot_process.rs`)**: switched Python console `StreamHandler` to `sys.stdout` and unified `[PROGRESS]` / `[SUMMARY]` parsing on both `stdout` and `stderr`.
- **UAC-Safe Persistence & Device Safety (`config_store.rs`, `dev_auth.rs`, `bot_process.rs`, `lib.rs`)**: migrated config & auth storage to `%APPDATA%` (`app_config_dir()`), replaced blocking polling with async `spawn_blocking` + background USB watcher, added `session_dirty.json` crash recovery, propagated `-s <serial>` / `ADB_SERIAL` + `stay_on_while_plugged_in` restore, and added native folder picker (`tauri-plugin-dialog`).
- **Stats Consistency & Privacy Hygiene**: unified `#4 = -25` trophy delta in `OverviewView`, preserved interrupted matches (`place = 0`) in `stats_reader.rs`, removed personal ADB serial from browser mock data, and removed duplicate `v*` tag trigger from legacy PyInstaller workflow (`build-exe.yml`).

---

## [0.6.0] — 2026-12-26 — Stockfish P5 (Symmetric Multi-Ruler Self-Play, On-Policy $V_\phi^{(1)}$, PolicyNet $\pi_\theta$ & PSRO League)
*Author: [@akatsuki-cyber](https://github.com/akatsuki-cyber)*

### Added
- **Strictly Symmetric 5-Ruler / 11-Modifier Arena (`sim/tournament_lab.py`, `config/rulers.py`)**:
  - Eliminated Seat-0 scouting omniscience (`scouting_mode="fair_symmetric"`): every seat scouts only its next paired opponent's deployed field (never hidden bench), prunes stale snapshots, and shares league modifier visibility.
  - Added 5th Season 12 ruler `goblin_queen`, `OpponentArchetype.planner_factory` (all 4 seats running full `ExpectimaxPlanner`), `play_symmetric_4player_lobby()`, and optional native Rust `use_fastfight=True` (`7,404` 6v6 battles/s local, `12,955`/s CI).
- **On-Policy Self-Play Pipeline & AWR Policy Network $\pi_\theta(a \mid s)$ (`core/policy_net.py`, `ml/train_p5_selfplay.py`)**:
  - Trained across symmetric 5-ruler 11-modifier lobbies with counterfactual monotonicity regularization (`3★ >> 3-copy`, `+elixir >> -elixir`) and causal promotion gate for $V_\phi$ (keeping monotonic `models/tournament_value_net.npz` until an on-policy candidate passes both RMSE & causal checks).
  - **AWR `PolicyNet` $\pi_\theta(a \mid s)$ exported** (`models/policy_net.npz`, `71.8 KB`, `1.6 µs/action`): **`93.7 %`** Top-1 holdout accuracy (`93.6 %` high-advantage on `7,626` unseen decisions), wired into `ExpectimaxPlanner` (`enable_policy_prior=True`, CRN fair-symmetric OOS `n=200`: `Top 2 74.0% → 75.0%`, `+0.10 ± 0.35` trophies).
- **PSRO Multi-Ruler League (`sim/psro_league.py`, `sim/psro_league.json`)**:
  - Empirical 7-policy × 5-ruler × 11-modifier symmetric meta-game solved via Regret-Matching+ (`duality_gap = 0.000317`, `nash_exploitability = 0.0002`).
- **Governance & Security**: Enabled GitHub Branch Protection on `main` (PR required, `@akatsuki-cyber` code owner review, strict `verify` CI check, no force pushes).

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
