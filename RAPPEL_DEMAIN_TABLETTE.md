# Rappel Demain — Validation Live Tablette (Merge Tactics Bot)

Date de mise à jour : 2026-12-21 (nuit)  
Workspace : `C:\Users\kojik\.gemini\antigravity\scratch\merge-tactics-bot`  
État code : **14/14 suites, 64/64 tests OK**, `compileall` exit 0, CI `.github/workflows/tests.yml` prête.

---

## 1. Déjà prêt sur ce PC
- **ADB installé** : `Google.PlatformTools` **v37.0.4** (`Android Debug Bridge 1.0.41`).
  - Redémarre ton terminal PowerShell pour que `adb` soit dans le `PATH`.
  - Chemin direct de secours si besoin :
    `C:\Users\kojik\AppData\Local\Microsoft\WinGet\Packages\Google.PlatformTools_Microsoft.Winget.Source_8wekyb3d8bbwe\platform-tools\adb.exe`
- **Cerveau & vision prêts** :
  - `TurnSearchPlanner` v2 actif par défaut (`--planner search`, `greedy` dispo pour A/B test).
  - Scouting Blackjack R4+ (`max 4` noms ennemis via SIFT, budget `2,2 s`) → alimente `PoolTracker` (`eliminate_opponent` + `prune_stale_opponents`) **et** `PlacementSolver` (micro-sim 2D `8×5`).
  - Quêtes T1/T3 re-validées & contextuelles (`round_num`, `hp`).
  - Watchdog runtime (`core/watchdog.py` : `stale_round`, `frozen_frame`, `reconnect`/`stop`).
- **Outils d'analyse prêts** :
  - `utils/stats_report.py` (`voir_stats.bat`)
  - `utils/autopsy_rounds.py` (`TOP 3 ERREURS EV` sur `logs/rounds.jsonl`)
  - `utils/calibrate_lab.py` (accuracy W/L, micro-sim 2D, MAE & biais signé PV vs `tournament_lab.py`)
  - `utils/cr_api_sync.py` (recoupement optionnel des trophées via variable d'environnement `CR_API_TOKEN`)
- **Note `run_tablet.py`** : si tu as un terminal déjà ouvert, ouvre-en un nouveau pour que `adb` soit reconnu dans le `PATH`.

---

## 2. Checklist de demain (brancher et tester)
1. Brancher la tablette **Redmi Pad Pro (`2405CRPFDG`)** en USB avec **Débogage USB** actif.
2. Ouvrir un **nouveau** terminal PowerShell et vérifier :
   ```powershell
   adb version
   adb devices
   ```
3. Ouvrir *Clash Royale : Merge Tactics* en **espagnol**, prêt sur l'écran `Batalla`.
4. Lancer **1 partie complète** de validation (`search` par défaut) :
   ```powershell
   cd "C:\Users\kojik\.gemini\antigravity\scratch\merge-tactics-bot"
   .\.venv\Scripts\python.exe run_tablet.py --ruler royale_king --matches 1 --planner search
   ```
   *(Pour A/B test face à l'ancien glouton : `--planner greedy`.)*
5. En fin de partie, lancer les 3 rapports :
   ```powershell
   .\.venv\Scripts\python.exe utils\stats_report.py --last 1
   .\.venv\Scripts\python.exe utils\autopsy_rounds.py --last 1
   .\.venv\Scripts\python.exe utils\calibrate_lab.py
   ```

---

## 3. Points précis à vérifier dans les logs demain
- **Scouting Blackjack `[SCOUT]`** : `named=[valkyrie(3*), ...]` remonte-t-il bien sans dépasser `2,2 s` ni manger le chrono ?
- **Micro-sim 2D `[BOARD] solver sim2d:...`** : les swaps améliorent-ils le placement sans jamais écraser une `2★/3★` ?
- **Watchdog `[WATCHDOG]`** : aucune fausse alerte `frozen_frame` ou `stale_round` pendant un match normal ?
- **Quêtes T1/T3 & templates** : vérifier `debug_images/rewards/unknown_*.png` et si de nouveaux leaders adverses apparaissent (compléter `templates/rulers/`).
- **Correctifs pré-existants** : enchaînement Quête #2 + #3, `fast-swipe` à `280 ms`, `equipment_lance`, détection exacte `#1..#4`.
- **Télémétrie `logs/rounds.jsonl`** : `planner`, `hp_start/end/delta`, `result`, `decision_trace`, `enemy_units`, `enemy_copies` bien écrits ?

---

## 4. Prompt prêt à copier-coller dans Antigravity demain
> *« J'ai branché ma tablette (`adb` v37.0.4 installé). Vérifie `adb devices`, fais-moi lancer 1 partie avec `run_tablet.py --ruler royale_king --matches 1 --planner search`, puis fais une autopsie complète de `logs/bot.log`, `logs/matches.log`, `utils/autopsy_rounds.py --last 1` et `utils/calibrate_lab.py` (vérifie aussi `logs/rounds.jsonl` et `debug_images/rewards/unknown_*.png`). Liste chaque bug vision/stratégie à corriger et les écarts Sim-to-Real détectés pour calibrer `sim/tournament_lab.py` avant l'objectif 30 matchs live. »*

---

## 5. Rappel technique (reprise ultérieure)
- **Ne pas lancer de CMA-ES / RL massif** tant que `utils/calibrate_lab.py` n'a pas été confronté à **15–30 manches réelles**.
- **Accélération future ×10–×50** : les micro-optimisations Python (`traits.py` `lru_cache` + `_select_targets` single-pass, `51,6 lobbies/s`, RNG bit-for-bit identique) atteignent le plafond du Python pur — le prochain vrai saut de vitesse passera par **Numba/Cython/Rust** uniquement si on lance du RL massif.
