# HANDOFF_LLM — Reprise immédiate du projet Merge Tactics Bot

> **But de ce fichier** : donner en < 60 lignes tout le contexte opérationnel à un nouvel agent/LLM (Claude Code, Codex, GitHub Copilot, Antigravity) sans relire l'historique. Complète `AGENTS.md`.

## 1. État exact au 2026-12-22 (Hotfix P4.9b validé)
- **Dépôt local** : `C:\Users\kojik\.gemini\antigravity\scratch\merge-tactics-bot` (Windows 11, PowerShell 5.1 — utiliser `;`, jamais `&&`).
- **Python venv** : `.\.venv\Scripts\python.exe` (Python 3.12, `numpy`, `opencv-python`, `onnxruntime`, `PyAV`).
- **Tablette** : Xiaomi Redmi Pad Pro (`d5d42253`), Clash Royale UI espagnol, `run_tablet.py` passe en `900x1600` + `stayon usb` et restaure `1600x2560` automatiquement à l'arrêt.
- **Validation** : `207/207` tests unitaires OK (`compileall` exit `0`) ; OOS `n=500` (`seeds 95000..95499`, `mixed`, `ExpectimaxPlanner`) = **`+11,63 ± 0,86` troph/m** (`Top 1 = 38,0 %`, `Top 2 = 70,8 %`).
- **Performance live récente (P4.8 + P4.9, 5 matchs)** : **`4/5` Top 2 (`80 %`, `+50` trophées nets)**, `0` crash, `0` unknown reward (`29` templates), dataset P3 = **`1 043` crops (`29/29` classes)**.

## 2. Architecture active en live
- **Entrée** : `run_tablet.py --matches N --collect-dataset` -> `bot.py` (`scrcpy` v5.0.1 binaire 60 Hz + fallback ADB v37.0.4).
- **Cerveau** : `core/expectimax_planner.py` (hérite de `TurnSearchPlanner` -> `DeployPlanner` dans `core/strategy.py`) + surrogate neuronal `models/combat_surrogate.npz` (`91,0 %` W/L, `0,14 ms`/duel) + ICM 4 joueurs (`all_players_hp()`).
- **Vision 0-tap** : `core/yolo_vision.py` (`models/unit_crop_clf.onnx` `98,1 %` précision à `conf >= 0,72` + `models/board_yolo.onnx` `YOLOv11n` `mAP50=71 %`), grounding dans `core/state_grounding.py`, lecture barres/shop/élixir dans `core/board_state.py`.
- **Plateau & placement** : `core/board_manager.py` (déploiement `BENCH_CELLS`, `star swap`, `_surrogate_multi_swap` `C(n,k)<=84`, mode 1v1 turbo `280 ms` drags / `4` swaps) + `core/placement_solver.py` (micro-sim 2D).
- **Simulateur & labo** : `sim/tournament_lab.py` (règles Saison 12 auditées, `evaluate_config`, `utils/calibrate_lab.py`, `utils/autopsy_rounds.py`).

## 3. Invariants critiques (NE JAMAIS RECASSER)
1. **YOLO vs `state.copies`** : `YoloBoardDetector` (`source="yolo"`) ne doit **JAMAIS** écrire `state.copies` ; seul `UnitCropClassifier` (barres ancrées, `conf >= 0,85` pour nouvelles troupes) est autorisé dans `reconcile_state_with_perception`.
2. **`_is_dead_chase` (`core/turn_search.py`)** : garder `include_shop=True` (`False` fait régresser l'OOS de `-0,78` troph/m).
3. **`late_full_comp` Step 3a** : filtrer uniquement Tier C hors-plan (`comp == 1`) ; filtrer Tier B perd `-0,39` troph/m.
4. **Mannequin (`trait_dummy`)** : `visual_board_cap = team_cap + state.num_dummies` partout (`board_manager.py` ET `strategy.py`), exclu des swaps/doublons/grounding, profil 2D `0` DPS frontline.
5. **Drag banc** : toujours saisir depuis `BENCH_CELLS[slot_idx]` (`_bench_grab_point`), jamais `bu.y - 25` (les grandes troupes ont des barres hautes à `y=1135..1180`).
6. **Git** : `AGENTS.md` et `.github/agents/superviseur.agent.md` sont volontairement non commités sauf demande explicite de l'utilisateur.

## 4. Commandes essentielles (PowerShell 5.1)
```powershell
Set-Location "C:\Users\kojik\.gemini\antigravity\scratch\merge-tactics-bot"
.\.venv\Scripts\python.exe -m compileall -q core config bot.py run_tablet.py tests
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
.\.venv\Scripts\python.exe -u run_tablet.py --matches 3 --collect-dataset
```

## 5. Prochaines priorités
1. **Validation live élargie post-P4.9b** (`≥ 5–10` matchs, Wi-Fi stable) : convertir les `#2/4` en `#1/4` réguliers et vérifier `Top 2 ≥ 55–65 %`.
2. **Entraînement 1v1 dédié (`R6–R9`)** dans `sim/` : contre-placement tardif, multi-swaps rapides, timing rolls/denial en duel final.
3. **Ré-entraînement `models/unit_crop_clf.onnx` (`29/29` classes)** une fois `royal_giant` (`1`) et `archer_queen` (`2`) plus représentés dans `dataset/crops/`.
4. **P5 (« Stockfish »)** : simulateur Rust (`PyO3`) ×200 + Ligue PBT / `MaskablePPO` multi-leaders.
5. **Suivi Obsidian** : tenir à jour `C:\Users\kojik\Documents\Obsidian Vault\Projets\Merge Tactics Bot.md` et `Checklist Bot Gagnant Merge Tactics.md`.
