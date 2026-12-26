# Contributing to Merge Tactics Bot

Welcome! Thanks for helping build a strong, modular, open-architecture engine for **Clash Royale: Merge Tactics** (Season 12).

You do **not** need an Android device or a live game account to contribute to the AI engine, 2D Hex Rust simulator, neural models, or unit tests.

---

## 1. Quick Local Setup (No Device Required)

### Prerequisites
- **Python 3.10+** (CI runs **Python 3.12**)
- Optional (for native Rust simulator compilation): **Rust stable** (`cargo`)
- Optional (for live device runs): **ADB** + **scrcpy** + Android device (currently calibrated for Spanish UI at `900×1600`)
- Optional (for Windows desktop UI): **Node.js 20+** + **Rust** (`dashboard-tauri/`)

### Install & Verify
```bash
# 1. Clone and create a virtual environment
git clone https://github.com/akatsuki-cyber/merge-tactics-bot.git
cd merge-tactics-bot
python -m venv .venv

# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Run syntax check + full test suite (~60s, 320+ tests)
python -m compileall -q bot.py run_tablet.py config core sim ml tests utils
python -m unittest discover -s tests -p "test_*.py"
```

### Build the Native Rust 2D Hex Engine (`sim_fastfight/`)
```bash
cd sim_fastfight
cargo test --release
cargo build --release
./target/release/fastfight --bench 5000
```
Place the compiled binary at `sim/bin/fastfight.exe` (Windows) or `sim/bin/fastfight` (Linux/macOS), or download the latest artifact from the **`Build FastFight Rust Engine`** GitHub Actions workflow. When absent, `sim/fastfight_bridge.py` falls back seamlessly to the 1:1 Python reference `sim/combat_2d.py`.

---

## 2. Where to Contribute (High-Impact Areas)

| Area | Key Files | Good Starting Tasks |
|---|---|---|
| **P5 — Symmetric Self-Play & PSRO** | `sim/tournament_lab.py`, `sim/self_play.py`, `ml/train_p3_value_net.py`, `core/bellman_search.py` | Remove Seat-0 scouting omniscience, retrain $V_\phi(s)$ on-policy over Bellman rollouts, train neural policy $\pi_\theta(a \mid s)$ across all 5 rulers |
| **2D Hex Engine & Rust Parity** | `sim/combat_2d.py`, `sim_fastfight/src/`, `sim/fastfight_bridge.py` | Add remaining Season 12 league modifiers, benchmark throughput, keep Python ↔ Rust parity 100 % exact |
| **Vision & Multi-Locale Support** | `core/board_state.py`, `core/yolo_vision.py`, `config/locales.py`, `utils/audit_video.py` | Add English/French/multi-resolution UI calibration profiles, improve board crop coverage via offline MP4 replay (`utils/audit_video.py`) |
| **Desktop Dashboard (Tauri v2)** | `dashboard-tauri/` | UX polish, cross-platform builds, telemetry visualizations |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the full module map.

---

## 3. Scientific Evaluation Rules (For AI / Strategy Changes)

To prevent regressions disguised as intuition:
1. **Every change** must pass `compileall` and the full `unittest discover` suite.
2. **Every AI / strategy / planner change** must be validated **out-of-sample** with **Common Random Numbers (CRN)** on `sim/tournament_lab.py` (`n >= 250` unseen seeds, reporting mean trophies ± standard error, `z`-score, Top 1 %, and Top 2 %).
3. **Never alter `config/board_layout.py` coordinates (`900×1600`)** without real-device calibration evidence, and preserve `sim/tournament.py` (legacy reference).
4. **Offline video replay & shadow mode** allow safe live-vision testing without touching a match:
   ```bash
   python utils/audit_video.py path/to/recording.mp4
   python bot.py --observe   # read-only mode (0 taps, 0 swipes)
   ```

---

## 4. Git Workflow, History & Attribution

Every contributor is credited automatically through GitHub's commit history, `git blame`, and **Insights → Contributors**:
1. Create a focused feature branch from `main`:
   ```bash
   git checkout -b feat/short-topic-name
   ```
2. Use clear conventional commit messages (`feat(sim): ...`, `fix(vision): ...`, `perf(rust): ...`, `docs: ...`).
3. If pairing with another contributor, add a trailer in the commit message:
   ```text
   Co-authored-by: Name <github-noreply@users.noreply.github.com>
   ```
4. Open a **Pull Request** against `main` using the PR template and add a brief entry under `[Unreleased]` in [`CHANGELOG.md`](CHANGELOG.md) for user-visible or architectural changes.

---

## 5. Privacy & Security Hygiene

Before committing, verify you are **not** adding:
- `.env` files, API tokens (`CR_API_TOKEN`), passwords, or `config/dev_auth.json`
- Personal device ADB serials, local machine paths, or private gameplay logs (`logs/`, `dataset/`, `debug_images/` are gitignored)
- Uncompressed training dumps or large temporary binaries (`*.pt`, `*.mp4`, `sim/bin/`, `target/`)
