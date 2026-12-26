# Merge Tactics Bot & Control Dashboard

> **Autonomous AI Engine & Native Windows Dashboard for *Clash Royale: Merge Tactics* (Season 12)**
> *Status*: Active R&D (**Stockfish P0–P5 implemented** — Rust/Python 2D Hex simulator, ONNX 0-tap vision, 2D Set-Transformer combat surrogate, on-policy Tournament Value Net $V_\phi^{(1)}(s)$, AWR Policy Net $\pi_\theta(a \mid s)$, depth 2–3 Bellman Expectimax, Markovian ICM, Nash 1v1 counter-placement & symmetric 5-ruler PSRO league). Live Android execution (`900×1600` Spanish UI via USB/ADB + `scrcpy`) is still evolving; the simulator, AI modules, and test suite run **100 % headless** on Windows/Linux/macOS.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Rust](https://img.shields.io/badge/FastFight-Rust%202D%20Hex-orange.svg)
![ONNX](https://img.shields.io/badge/Vision%20%26%20Spatial-ONNX-purple.svg)
![Dashboard](https://img.shields.io/badge/Dashboard-Tauri%20v2-38BDF8.svg)
![Tests](https://img.shields.io/badge/Tests-320%2B%20passing-brightgreen.svg)

**New contributor?** Start with **[`CONTRIBUTING.md`](CONTRIBUTING.md)** (no Android device needed) · See **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)** & **[`CHANGELOG.md`](CHANGELOG.md)**.

---

## Quick Start

### 1. Developer / Contributor Setup (Headless — No Device Required)
```bash
pip install -r requirements.txt
python -m compileall -q bot.py run_tablet.py config core sim ml tests utils
python -m unittest discover -s tests -p "test_*.py"
```

Optional native Rust 2D Hex combat engine (`sim_fastfight/`):
```bash
cd sim_fastfight && cargo test --release && cargo build --release
./target/release/fastfight --bench 5000
```
*(Or download `fastfight.exe` from the [`Build FastFight Rust Engine`](.github/workflows/build-fastfight.yml) GitHub Actions artifact and place it in `sim/bin/fastfight.exe`. Without the binary, `sim/fastfight_bridge.py` falls back automatically to the 1:1 Python engine `sim/combat_2d.py`.)*

### 2. Offline Video Replay & Shadow Mode (Zero-Risk Live Vision Testing)
```bash
# Replay any recorded gameplay MP4 through the live ONNX/OpenCV vision stack
python utils/audit_video.py logs/recordings/session_example.mp4

# Run against a connected device in read-only mode (0 taps, 0 swipes)
python bot.py --observe
```

### 3. Live Android Run (Windows Dashboard `.exe` or CLI)
- **Windows GUI (recommended for end users)**: download `merge-tactics-dashboard.exe` from [`build-tauri-exe.yml`](.github/workflows/build-tauri-exe.yml) — see **[`docs/DASHBOARD_GUIDE.md`](docs/DASHBOARD_GUIDE.md)**.
- **CLI (PowerShell)**:
  ```powershell
  .\.venv\Scripts\python.exe run_tablet.py --matches 5
  .\.venv\Scripts\python.exe utils\auto_audit.py --last 5 --sync-bugs
  ```
*(Ready-to-use Windows `.bat` shortcuts live in [`scripts/`](scripts/).)*

---

## Repository Structure

```text
├── bot.py                  # Main live loop (phases, orbs, quests, --observe, .pause/.stop)
├── run_tablet.py           # USB tablet wrapper (forces 900×1600 + guaranteed wm size reset)
├── core/                   # AI Brain, 0-tap ONNX Vision, Transactional Board Execution
│   ├── expectimax_planner.py   # Turn planner (Bellman stopping + PolicyNet prior + Markovian ICM)
│   ├── bellman_search.py       # Depth 2–3 Expectimax & Bellman optimal stopping on V_phi(s)
│   ├── tournament_value_net.py # On-policy Tournament Value Network V_phi(s) -> (P(#1)..P(#4)) (2 µs)
│   ├── policy_net.py           # AWR Neural Policy Network pi_theta(a | s) (84 dims, 1.8 µs/action)
│   ├── spatial_surrogate.py    # 2D Set-Transformer ONNX combat surrogate (0.48 ms, 15-bin dmg)
│   ├── icm.py                  # Markovian 4-player ICM (Ghost Rounds + negative HP overflow)
│   ├── pool_tracker.py         # Shared hypergeometric + Bayesian pool & exact chance buckets
│   ├── placement_solver.py     # 2D micro-sim + Regret-Matching+ Nash 1v1 counter-placement
│   ├── board_manager.py        # Transactional drags (_verified_drag), swaps, auto-equip
│   ├── board_state.py / yolo_vision.py / state_grounding.py  # Hybrid ONNX/OpenCV perception
│   └── flight_recorder.py / scrcpy_controller.py / adb_controller.py
├── sim/                    # 4-player lab (`tournament_lab.py`), 2D Hex (`combat_2d.py`), PSRO league (`psro_league.py`), Rust bridge
├── sim_fastfight/          # Native Rust 2D Hex combat engine (dt=0.1s, 12 traits, 12 items, NDJSON daemon)
├── ml/ & models/           # Training pipelines & exported ONNX/NumPy models
├── config/                 # Season 12 troops, traits, quests, modifiers, rulers, 900×1600 layout
├── dashboard-tauri/        # Native Windows desktop app (Tauri v2 + React/TS/Tailwind + Rust IPC)
├── data/                   # Live-synced bug registry (`bugs_registry.json`) & meta research notes
├── utils/                  # `auto_audit.py`, `audit_video.py`, `calibrate_lab.py`, `stats_report.py`
├── docs/                   # `ARCHITECTURE.md`, `DASHBOARD_GUIDE.md`
├── scripts/                # Windows `.bat` shortcuts
└── tests/                  # 40+ unit & regression test suites (`unittest`)
```

---

## Core Technical Highlights

- **Vision & Execution (P0 + P1)**: `ShopCardClassifier` ONNX (`100 %` SIFT agreement, `2.8×` faster), 3-zone + OOD `_background` `UnitCropClassifier`, `_verified_drag` pixel-delta confirmation, `fast_sell` swipe profile, `scrcpy` H.264 auto-reconnect, `--observe` shadow mode & `audit_video.py`.
- **Unified 2D Hex Simulation (P2)**: `8×5` staggered hex arena (`dt = 0.1 s`, `SplitMix64`, all 29 troops + `trait_dummy` + `skeleton`, all 12 traits incl. Goblin elixir, 12 carrier-bound items, 5 rulers) implemented 1:1 in Python (`sim/combat_2d.py`) and native Rust (`sim_fastfight/`).
- **Neural Evaluation (P3)**: `SpatialCombatSurrogate` Set-Transformer ONNX (`0.48 ms`, `83.83 %` holdout W/L, 15-bin signed damage PMF) + `TournamentValueNet` $V_\phi(s)$ (`2.0 µs`, **`72.0 %` vs `62.3 %`** pure-HP ICM Top-2 accuracy on `8,142` unseen states).
- **Search & Game Theory (P4)**: Exact Markovian 4-player ICM (`0.43 ms`, Ghost Rounds + negative-HP overflow), Bayesian pool + telescoping chance buckets, depth 2–3 Bellman optimal stopping, and **Regret-Matching+ Nash 1v1** counter-placement (`+9.6 pts` worst-case / `+9.5 pts` mean 2D win rate on 20 unseen adversarial matchups, `duality_gap = 0.00000`, `16.3 ms` with native Rust `fastfight.exe`).
- **Symmetric Self-Play & PSRO League (P5)**: Zero Seat-0 scouting omniscience (`scouting_mode="fair_symmetric"`), all 5 Season 12 rulers (incl. `goblin_queen`) & all 11 modifiers, counterfactual-monotonic on-policy self-play pipeline (`ml/train_p5_selfplay.py`), AWR `PolicyNet` $\pi_\theta(a \mid s)$ (`71.8 KB`, `1.6 µs/action`, `93.7 %` holdout Top-1 acc, `+0.10` troph / `+1.0 pt` Top-2 CRN OOS), and 7-policy 5-ruler PSRO Meta-Nash solver (`sim/psro_league.py`, `duality_gap = 0.00032`).
- **Privacy & Security**: 100 % local execution, no SQL database, PBKDF2-HMAC-SHA256 (`100,000` iters) Developer Mode lock in `dashboard-tauri/`, zero secrets or personal device files tracked in Git.
