# Architecture — Merge Tactics Bot

Vue d'ensemble structurée des composants du projet.

---

## 1. Carte des dossiers

```text
merge-tactics-bot/
├── bot.py                  # Boucle principale : phases, orbes, quêtes, [PROGRESS], .pause/.stop
├── run_tablet.py           # Wrapper tablette : force 900×1600 puis garantit wm size reset
├── dashboard-tauri/        # Dashboard desktop Windows v2.0.0 (Tauri v2 + React/TS + Rust)
│   ├── src/                # Interface : PlayerView, Overview, Console, History, Bugs, Settings
│   └── src-tauri/src/      # Backend Rust : bot_process, bugs_reader, dev_auth, config_store, prereqs, stats_reader
├── dashboard.py            # Launcher Python de secours (customtkinter)
├── scripts/                # Raccourcis Windows (.bat) : lancer bot, tests, stats, auto-audit, reset écran
├── docs/                   # Guides utilisateur & architecture
├── config/                 # Données Saison 12 : unités, traits, quêtes, modificateurs, géométrie 900×1600
├── core/                   # Cœur IA, vision & transport
│   ├── expectimax_planner.py   # Décision tour par tour (Bellman Stopping + PolicyNet + ICM Markovien)
│   ├── bellman_search.py       # Recherche Expectimax profondeur 2–3 + arrêt optimal sur V_phi(s)
│   ├── policy_net.py           # Réseau de politique AWR pi_theta(a | s) P5 (84 dims, 1,8 µs/action)
│   ├── turn_search.py          # Recherche combinatoire + PoolTracker hypergéométrique
│   ├── strategy.py             # RunState, DeployPlanner (achats, financement, ventes 0-tap)
│   ├── spatial_surrogate.py    # Set-Transformer 2D ONNX P3 (0,48 ms, dist. dégâts 15 classes)
│   ├── tournament_value_net.py # Réseau de valeur on-policy V_phi(s) P5 (NumPy 2 µs, 76,1 % Top 2)
│   ├── combat_surrogate.py     # Réseau MLP NumPy legacy (91,46 % W/L holdout)
│   ├── icm.py                  # ICM Markovien 4J P4 (Ghost Rounds + overflow PV négatif + PMF 15 classes)
│   ├── pool_tracker.py         # Probabilités exactes du pool partagé + prior bayésien & buckets exacts
│   ├── board_manager.py        # Déploiement, swaps vérifiés (_verified_drag), équipements, resync 0-tap
│   ├── placement_solver.py     # Micro-simulation 2D + Nash 1v1 Regret-Matching+ sur FastFight P4
│   ├── board_state.py          # Vision OpenCV (shop, élixir, barres PV, étoiles 1★-4★, Ghost Round)
│   ├── yolo_vision.py          # Inférence ONNX 0-tap (UnitCropClassifier 3 zones + ShopCardClassifier)
│   ├── state_grounding.py      # Réconciliation écran ↔ mémoire interne
│   ├── flight_recorder.py      # Boîte noire visuelle async (JPEG annotés + events.jsonl)
│   ├── scrcpy_controller.py    # Flux vidéo H.264 + contrôle binaire (+ auto-reconnexion & MP4)
│   └── adb_controller.py       # Transport ADB de secours
├── data/                   # Registre structuré des bugs (`bugs_registry.json`) & méta-recherches
├── sim/                    # Simulateur 4J (`tournament_lab.py`), 2D Hex (`combat_2d.py`), ligue PSRO (`psro_league.py`), pont Rust (`fastfight_bridge.py`)
├── sim_fastfight/          # Moteur natif Rust 2D Hex (`dt=0,1s`, 12 traits, 12 objets liés, daemon NDJSON)
├── ml/                     # Entraînement surrogate, Set-Transformer 2D, V_phi(s), PolicyNet P5 & classifieurs ONNX
├── models/                 # Poids compilés (`spatial_surrogate.onnx`, `tournament_value_net.npz`, `policy_net.npz`, `shop_card_clf.onnx`, `unit_crop_clf.onnx`, `combat_surrogate.npz`)
├── templates/              # Templates OpenCV (unités, récompenses, modificateurs, rulers, boutons)
├── utils/                  # Auto-audit (`auto_audit.py`), replay MP4 (`audit_video.py`), calibration (`calibrate_lab.py`), stats (`stats_report.py`)
└── tests/                  # 48 suites unitaires complètes (`unittest`, 355 tests)
```

---

## 2. Communication Dashboard Rust ↔ Bot Python

1. **Lancement sécurisé** : `bot_process.rs` démarre `.venv/Scripts/python.exe -u run_tablet.py` sans shell (`CREATE_NO_WINDOW`).
2. **Flux temps réel (`stdout`/`stderr`)** :
   - Chaque ligne est classée (`INFO`/`WARN`/`ERROR`/`DEBUG`) et émise sur `bot:log`.
   - Les marqueurs `[PROGRESS] match=X/Y round=R phase=P hp=H` alimentent `bot:progress` (suivi live en Mode Joueur).
   - Les lignes `[SUMMARY]` alimentent `bot:match_summary` (mise à jour instantanée de l'historique).
3. **Pause & Arrêt coopératifs** :
   - **Pause** écrit `logs/.pause` ; `bot.py` suspend immédiatement la boucle et reprend dès suppression du fichier.
   - **Arrêt** écrit `logs/.stop` et laisse `3,5 s` à `run_tablet.py` pour exécuter `restore_resolution()` proprement, avec fallback `taskkill /T /F` + `adb shell wm size reset` garanti.
4. **Registre de bugs dynamique** :
   - `bugs_reader.rs` surveille `data/bugs_registry.json` toutes les `1,5 s` et émet `bugs:updated`.
   - `utils/auto_audit.py --sync-bugs` met à jour `data/bugs_registry.json` de manière idempotente (via `synced_match_ids`).
