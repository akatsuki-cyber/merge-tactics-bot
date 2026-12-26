# Merge Tactics AI Lab & Control Dashboard (`v2.0.0`)

**An open-source AI research engine, native Rust 2D Hex combat simulator, and Windows desktop control app for *Clash Royale: Merge Tactics* (Season 12).**

Analyze matchups at `~7,400–12,900 duels/s` in the interactive 2D Hexagonal Combat Laboratory, audit round-by-round decisions offline, observe live matches in zero-input `--observe` shadow mode, or explore the full Expectimax/Bellman, Markovian ICM, Nash 1v1, and ONNX vision research stack.

![Version](https://img.shields.io/badge/Release-v2.0.0-6366F1.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Platform](https://img.shields.io/badge/Windows-Desktop%20App-38BDF8.svg)
![Android](https://img.shields.io/badge/Android-USB%20%2F%20ADB-3DDC84.svg)
![Tests](https://img.shields.io/badge/Tests-355%20passing-brightgreen.svg)

> **Non-Commercial Research & Fan Content Notice**: This material is unofficial and is not endorsed by Supercell. For more information see [Supercell's Fan Content Policy](https://supercell.com/en/fan-content-policy/). Automating live gameplay may violate Supercell's Terms of Service — use the offline **2D Hex Combat Lab**, **headless tournament simulator**, and read-only **`--observe` shadow mode** for compliant analysis and research.

<p align="center">
  <img src="docs/screenshots/demo-combat-lab.gif" alt="2D Hex Combat Laboratory — Live Last Loss Replay, AI Counter-Placement, Equipment & Damage PMF (100% English UI)" width="900" />
</p>

---

## Why Use Merge Tactics Bot?

- **Simple Windows App (No Coding Needed)**: Launch, pause, resume, or stop sessions in one click, set an exact match count (or non-stop mode), and watch your round, HP, and trophy progress update live.
- **Smart Real-Time Gameplay**: Manages elixir economy, 2★/3★/4★ merges, trait synergies, item equips, quest rewards, elixir orbs, and counter-positioning against your opponent — all automatically.
- **Built-In Counter-Placement Laboratory**: Lost a close round? Open the **Laboratory** to replay your last lost round, see how you could have positioned your cards or equipment to win instead, and test your own layouts interactively.
- **Safe Screen Handling**: Automatically sets the required display resolution (`900×1600`) when starting and restores your phone/tablet's original resolution as soon as the session ends or stops.
- **100% Local & Private**: Everything runs locally on your PC. No account, no cloud server, no database, and no data ever leaves your computer.
- **Automatic Recovery**: Handles reconnect popups, lobby overlays, and match transitions without getting stuck.

---

## Dashboard & Laboratory Preview

### 1. Player Mode — Ready in One Click
Clean home screen with automatic Android USB/Wi-Fi detection, visual Leader portrait selector, match-count presets, Night Mode, 0-click Coach HUD, live Top-2 KPIs, and recent matches with real trophy deltas (`+16`, `-1`).

![Player Mode — Ready](docs/screenshots/01-player-ready.png)

### 2. Interactive 2D Hexagonal Combat Lab
Enlarged Season 12 hexagonal arena with crisp troop portraits, visual Leader portrait pickers, trait synergy icons, star tiers (`1★–4★`), and zero-friction direct manipulation (**left-click `+` to add**, **drag & drop to move/swap or drop cards & equipment**, **right-click to remove**), backed by the native Rust 2D engine (`~4 ms` for 200 duels).

![2D Hex Combat Laboratory](docs/screenshots/02-combat-lab-hex.png)

### 3. Replay Your Last Lost Round, Apply AI Counter-Placement & Equipment
Click **Dernière défaite** right inside the hexagonal lab to load your real lost round with localized combat modifiers, inspect tactical move & item recommendations, apply the AI counter-placement in one click, or equip any Season 12 combat / legendary item.

| Last Lost Round Replay (`Round 4 · Boisson Monstrueuse`) | AI Counter-Placement & Visual Equipment Grid |
| :---: | :---: |
| ![Combat Lab — Last Lost Round](docs/screenshots/03-combat-lab-last-loss.png) | ![Combat Lab — Counter-Placement & Equipment](docs/screenshots/04-combat-lab-optimized.png) |

### 4. Visual Decision Autopsy
Review every recorded match round-by-round with visual team portraits, trait synergy icons, and a full **Shop Decision Trace** using real card portraits (bought merges, synergies, and economy holds), send any round straight into the 2D Hex Lab, or export a shareable Victory Card PNG.

![Visual Decision Autopsy](docs/screenshots/05-autopsy-timeline.png)

---

## What You Need Before Starting

1. **A Windows PC** (Windows 10 or 11) with [Python 3.10+](https://www.python.org/downloads/) installed.
2. **An Android phone or tablet** with **USB Debugging** enabled in *Developer Options* and a USB data cable.
3. **Clash Royale** installed on the Android device with the **in-game language set to Spanish (`Español`)** *(button and phase recognition is calibrated for the Spanish UI)*.
4. *(Recommended)* **ADB & `scrcpy`** for smooth, fast video streaming and responsive touch controls.

---

## Quick Start (3 Steps)

### Step 1 — Download the Project & Dashboard (`v2.0.0`)
1. Clone or download this repository to a folder on your PC (for example `C:\merge-tactics-bot`).
2. Download the ready-to-use Windows app (`merge-tactics-dashboard.exe` portable or `Merge.Tactics.Control_2.0.0_x64-setup.exe` installer) from the latest **[GitHub Release (`v2.0.0`)](https://github.com/akatsuki-cyber/merge-tactics-bot/releases/latest)** (or [`build-tauri-exe.yml`](.github/workflows/build-tauri-exe.yml)) and place the portable `.exe` inside the project folder.
3. *(Optional, for faster tactical placement)* Download `fastfight.exe` from the latest release (or [`build-fastfight.yml`](.github/workflows/build-fastfight.yml)) and place it in `sim/bin/fastfight.exe`. *(If skipped, the engine automatically falls back to its 1:1 Python 2D Hex reference `sim/combat_2d.py`.)*

### Step 2 — One-Time Setup
Open **PowerShell** inside the project folder and run:
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### Step 3 — Connect & Play
1. Connect your Android device via USB and accept the *"Allow USB Debugging"* prompt on screen.
2. Open **Clash Royale** in **Spanish (`Español`)** on the **Merge Tactics** lobby screen (where the **Batalla** button is visible).
3. Double-click **`merge-tactics-dashboard.exe`**, verify the green **Connected** indicator, pick your number of matches, and click **Launch**!

> Prefer the command line or shortcuts? Ready-to-use Windows `.bat` launchers live in [`scripts/`](scripts/), or run:
> ```powershell
> .\.venv\Scripts\python.exe run_tablet.py --matches 5
> ```
> Want to watch the bot's decisions with **zero taps/swipes** first? Use read-only shadow mode:
> ```powershell
> .\.venv\Scripts\python.exe bot.py --observe
> ```

---

## Guides & Documentation

- **[Dashboard User Guide](docs/DASHBOARD_GUIDE.md)** — Walkthrough of Player Mode, Laboratory, live progress, and Developer Mode.
- **[Technical Architecture](docs/ARCHITECTURE.md)** — Deep dive into the AI engine, 2D simulator, neural networks, and vision stack.
- **[Contributing Guide](CONTRIBUTING.md)** — How to test and contribute (no Android device required — the simulator and 355 tests run 100% headless).
- **[Changelog](CHANGELOG.md)** — Full version history and improvements.

---

<details>
<summary><strong>For Developers & AI Researchers (Technical Stack, Simulator & Tests)</strong></summary>

### Headless Test Suite (No Android Device Needed)
```bash
pip install -r requirements.txt
python -m compileall -q bot.py run_tablet.py config core sim ml tests utils
python -m unittest discover -s tests -p "test_*.py"
```

### Building the Native Rust 2D Combat Engine (`sim_fastfight/`)
```bash
cd sim_fastfight && cargo test --release && cargo build --release
./target/release/fastfight --bench 5000
```

### Under the Hood
- **Vision & Execution**: Hybrid ONNX (`ShopCardClassifier`, `UnitCropClassifier`, `YoloBoardDetector`) + OpenCV perception, `battle_start` enemy board & shield reader, post-match placement/trophy delta OCR, `_verified_drag` pixel confirmation, and `scrcpy` H.264 binary control.
- **2D Hex Combat Engine v2**: Deterministic `8×5` staggered hex simulator (`dt = 0.1 s`, 29 troops, 8 buildings, 12 traits, 12 bound items, 20 Season 12 modifiers, 4 special tiles, ability cast windups) with 100% Python ↔ Rust parity (`sim/combat_2d.py` ↔ `sim_fastfight/`).
- **Decision & Game Theory Stack**: Depth 2–3 Bellman Expectimax (`core/bellman_search.py`), 2D Set-Transformer ONNX combat surrogate (`core/spatial_surrogate.py`), on-policy Tournament Value Net (`core/tournament_value_net.py`), AWR Policy Net (`core/policy_net.py`), Markovian 4-player ICM (`core/icm.py`), Regret-Matching+ Nash 1v1 & Last Look pre-combat counter-placement (`core/placement_solver.py`).
- **Evaluation & Replay**: Symmetric 5-ruler tournament lab (`sim/tournament_lab.py`), human board Field League (`sim/field_env.py`), paired CRN A/B gatekeeper (`utils/paired_ab.py`), lost-round counter-placement replay (`utils/lab_replay.py`), and offline MP4 replay (`utils/audit_video.py`).

### Repository Layout
```text
├── bot.py / run_tablet.py   # Live headless loop & USB resolution wrapper
├── dashboard-tauri/         # Native Windows desktop app (Tauri v2 + React/TS + Rust)
├── core/                    # AI planners, ONNX/OpenCV vision, board execution
├── sim/ & sim_fastfight/    # 2D Hex Python/Rust combat engine, Field League & PSRO
├── config/                  # Season 12 data (troops, traits, 20 modifiers, rulers)
├── data/                    # Bug registry & MIT Season 12 reference datasets
├── ml/ & models/            # Training pipelines & exported ONNX/NumPy models
├── utils/                   # Lab replay, paired CRN A/B, auto-audit, video replay
├── docs/ & scripts/         # Guides and Windows .bat shortcuts
└── tests/                   # 48 unittest suites (355 passing tests)
```

</details>

---

## License, Attribution & Legal Disclaimer

- **License**: Source code is released under the **[MIT License](LICENSE)**.
- **Third-Party Data Attribution (MIT)**: Non-visual Season 12 reference datasets under `data/reference/` (`field_s12.json`, `troop_stats_reference.json`, `s12_mechanics.json`, `combat_params_s12.json`) are adapted from [`arapchonok/CR-Merge-Tactics-AI-Bot`](https://github.com/arapchonok/CR-Merge-Tactics-AI-Bot) under the MIT License (see [`data/reference/LICENSE_MIT_ARAPCHONOK.txt`](data/reference/LICENSE_MIT_ARAPCHONOK.txt)).
- **Supercell Fan Content Policy**: *This material is unofficial and is not endorsed by Supercell. For more information see [Supercell's Fan Content Policy](https://supercell.com/en/fan-content-policy/).*
- **Terms of Service & Fair Play**: This repository is a **non-commercial open-source AI, game-theory, and computer-vision research project**. Automating live matches on Supercell servers violates Supercell's Terms of Service and may result in account sanctions. Users are strongly advised to restrict usage to the **offline 2D Hex Combat Laboratory**, **headless simulator (`sim/`)**, **offline video audit (`utils/audit_video.py`)**, and **read-only `--observe` shadow mode** (`0` taps, `0` swipes).
- **Trademarks & Visual Assets**: *Clash Royale*, *Merge Tactics*, and all associated troop names, icons, and visual assets are trademarks and copyrights of Supercell Oy, included solely for non-commercial fan/research analysis. Any rights-holder removal request opened via GitHub Issues will be honored promptly.
