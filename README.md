# Merge Tactics Bot (Prototype expérimental)

> **Statut : Prototype en cours de développement — non prêt pour une utilisation grand public.**
> Ce dépôt est un projet expérimental personnel ciblant *Clash Royale : Merge Tactics* (**Saison 12**, UI espagnole, résolution forcée **`900×1600`** via USB/ADB + `scrcpy`). Les résultats live sont encore en phase de calibration/débogage (les gains hors-ligne ne sont pas encore convertis de manière stable en live).

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green.svg)
![ONNX](https://img.shields.io/badge/ONNXRuntime-0--tap-purple.svg)
![Tests](https://img.shields.io/badge/Tests-259%2F259-brightgreen.svg)

---

## État actuel du prototype

- **Ce qui fonctionne** :
  - Capture vidéo `scrcpy` H.264 + contrôle binaire bas niveau (fallback ADB).
  - Perception hybride **ONNX 0-tap** (`UnitCropClassifier` 29 classes + `YoloBoardDetector`) + SIFT.
  - Planificateur **`ExpectimaxPlanner`** avec surrogate neuronal pur NumPy (`models/combat_surrogate.npz`, `91.46%` W/L holdout), `PoolTracker` hypergéométrique, ICM 4 joueurs et solveur de placement 2D.
  - Boîte noire visuelle asynchrone **`FlightRecorder`** (`logs/flight_recorder/`) et auditeur automatique **`utils/auto_audit.py`** (10 invariants P0–P2).
  - Suite de **255 tests unitaires** (`compileall` + `unittest` + CI GitHub Actions).
- **Ce qui reste en cours / instable** :
  - Écart **Sim-to-Real** : l'IA performe bien en simulation (`~75% Top 2`), mais reste instable en live (désyncs mémoire, bounce-back sur plateau plein, lenteur de certaines ventes banc).
  - Dépendance stricte à l'UI **espagnole** (*Batalla*, *Vender*, *Jugar de Nuevo*) et à la géométrie **`900×1600`** (`config/board_layout.py`).
  - Sensibilité aux coupures réseau (`Conexión perdida`) et aux variations visuelles entre saisons.

---

## Arborescence principale

```text
dashboard-tauri/            # Dashboard desktop natif Windows (Tauri v2 + React/TS/Tailwind + Rust IPC)
dashboard.py                # Launcher GUI Python léger de secours (customtkinter)
bot.py                      # Boucle principale (matchs, phases, orbes, quêtes, fin de partie)
run_tablet.py               # Lanceur tablette (force 900×1600 puis wm size reset)
config/                     # Données Saison 12, géométrie 900×1600, traits, modificateurs, quêtes
core/
  expectimax_planner.py     # Planificateur principal (surrogate + ICM + tempo)
  turn_search.py            # Planificateur de recherche + PoolTracker
  strategy.py               # RunState & DeployPlanner (achats, ventes, fast-swipe)
  board_manager.py          # Optimisation plateau/banc, swaps, équipement & resync 0-tap
  board_state.py            # Vision OpenCV (shop, élixir, orbes, PV 4 joueurs, Ghost Round)
  placement_solver.py       # Placement tactique (micro-simulation 2D)
  combat_surrogate.py       # MLP NumPy de combat
  yolo_vision.py            # Inférence ONNX 0-tap (crop + YOLO)
  flight_recorder.py        # Boîte noire visuelle asynchrone (JPEG annotés + events.jsonl)
  scrcpy_controller.py      # Flux H.264 + contrôle binaire (+ fallback ADB)
sim/                        # Simulateur 4 joueurs (`tournament_lab.py`, `self_play.py`) — voir sim/README.md
ml/                         # Scripts d'entraînement surrogate & ONNX
models/                     # Modèle surrogate (`combat_surrogate.npz`)
templates/                  # Templates OpenCV (unités, récompenses, modificateurs, rulers, boutons)
utils/                      # `auto_audit.py`, `stats_report.py`, `autopsy_rounds.py`, `calibrate_lab.py`
tests/                      # 33 suites unittest
```

---

## Prérequis & lancement (Windows / PowerShell)

1. Python `3.10+` (recommandé `3.12`) avec environnement virtuel `.venv` :
   ```powershell
   pip install -r requirements.txt
   ```
2. Appareil Android branché en **USB** avec débogage USB actif, jeu **Clash Royale (Merge Tactics)** ouvert en **espagnol** sur l'accueil *Batalla*.
3. Lancer avec le **dashboard desktop Tauri v2** (`dashboard-tauri/`, recommandé — `.exe` natif Windows compilé via `.github/workflows/build-tauri-exe.yml` sur `workflow_dispatch` ou tag `v*`) :
   ```powershell
   cd dashboard-tauri
   npm.cmd install
   npm.cmd run dev          # aperçu UI (données mockées hors Tauri)
   # ou `npm.cmd run tauri dev` si Rust/Cargo + MSVC Build Tools sont installés localement
   ```
   *(Un launcher Python léger `dashboard.py` reste disponible en secours via `pip install -r requirements-dashboard.txt`.)*
4. Ou lancer directement en CLI (session bornée recommandée à ce stade prototype) :
   ```powershell
   .\.venv\Scripts\python.exe run_tablet.py --matches 5
   ```
   *(Options utiles : `--no-search`, `--no-record`, `--planner expectimax|search|greedy`, `--transport auto|scrcpy|adb`.)*

## Tests & auto-audit

```powershell
# Vérification syntaxe
.\.venv\Scripts\python.exe -m compileall -q bot.py run_tablet.py config core sim ml tests utils

# Suite complète de tests unitaires
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"

# Audit automatique des 5 derniers matchs (invariants + screenshots critiques)
.\.venv\Scripts\python.exe utils\auto_audit.py --last 5
```

---

## Notes & limites

- Les dossiers locaux (`logs/`, `debug_images/`, `dataset/`, `.venv/`), les fichiers `.env` et les notes/prompts internes ne sont pas versionnés sur GitHub (voir `.gitignore`).
- Aucune garantie de stabilité ni de performance : ce dépôt documente une recherche technique en cours.
