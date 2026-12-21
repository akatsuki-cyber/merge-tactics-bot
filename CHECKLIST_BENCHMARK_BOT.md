# Checklist & Benchmark — Conception des Bots *Merge Tactics* (Web vs État local vs Stockfish / SOTA)

> **Date de la dernière mise à jour** : 2026-12-21 (soir, post-P0/P1/P2/P3/P4 Stockfish Brain)  
> **Cible auditée** : `C:\Users\kojik\.gemini\antigravity\scratch\merge-tactics-bot` (Saison 12, Roi Royal, Git `main`, **133/133 tests OK**)  
> **Méthode** : confrontation factuelle entre (1) les projets *Merge Tactics* publics recensés en ligne, (2) les meilleures architectures publiques d'auto-battlers / Clash Royale (TFT, CR AI, pipelines `scrcpy` / YOLO / RL), et (3) l'état réel mesuré en live sur Redmi Pad Pro (`2405CRPFDG`, Android 14) et hors-échantillon (`sim/tournament_lab.py`).

---

## 0. Légende & Échelle d'évaluation

### Statuts de la checklist
- `[x]` — **Validé & présent** dans le code local (vérifié en tests et/ou en live).
- `[~]` — **Partiellement implémenté** (base fonctionnelle présente, mais calibration/couverture à finir).
- `[ ]` — **Absent** (écart identifié vers le niveau « Stockfish »).

### Niveaux de référence
- **N1 — Standard Web (*Merge Tactics* public)** : [`AdriaGual/merge-tactics-bot`](https://github.com/AdriaGual/merge-tactics-bot), datasets [Roboflow Universe](https://universe.roboflow.com/), trackers/planners ([mergetacticsbuild.com](https://mergetacticsbuild.com/), [`merge-tactics-tracker`](https://github.com/andrelsjunior/merge-tactics-tracker), [`merge-tactics-vue`](https://github.com/wai-doi/merge-tactics-vue)).
- **N2 — Avancé (dépasse l'existant *Merge Tactics*)** : ingénierie de compétition (pool hypergéométrique exact, simulateur calibré Sim-to-Real, CMA-ES, télémétrie EV, CI/tests).
- **N3 — SOTA / « Stockfish » (auto-battler & mobile gaming)** : [`sacha9214/clash-ai`](https://github.com/sacha9214/clash-ai), [`silverlight6/TFTMuZeroAgent`](https://github.com/silverlight6/TFTMuZeroAgent), [`MielPopsssssss/TFT_GOAT`](https://github.com/MielPopsssssss/TFT_GOAT), [`manhua-man/tft-bot`](https://github.com/manhua-man/tft-bot), `scrcpy` + YOLO temps réel + contrôle binaire + surrogate neuronal + MCTS/Expectimax + RL/PBT.

---

## 1. Cartographie de l'existant en ligne (Synthèse)

| Catégorie | Références publiques trouvées | Stack & Capacités clés | Limites constatées en ligne |
|---|---|---|---|
| **Bot *Merge Tactics* direct** | [`AdriaGual/merge-tactics-bot`](https://github.com/AdriaGual/merge-tactics-bot) | Python, OpenCV (template/SIFT), ADB, CLI headless, UI espagnole `900x1600`, plan fixe 6 troupes, *merge-first*, orbes, quêtes de leader. | Pas de tracker de pool partagé, pas de scouting ennemi, pas de simulateur, pas de solveur de placement, pas de télémétrie EV, dépendance langue ES + résolution fixe. |
| **Datasets CV *Merge Tactics*** | Roboflow Universe (`merge-tactics-board-v2`, `Merge Tactics Card Detection`, `merge-tactics-shop`, `Merge Tactics AI`) | Bounding boxes annotées exportables YOLOv8/v9/v11 pour cartes du shop et unités sur le plateau. | Souvent figés sur d'anciennes saisons ; qualité variable selon les skins et effets visuels. |
| **Compagnons / Trackers** | [mergetacticsbuild.com](https://mergetacticsbuild.com/), [`andrelsjunior/merge-tactics-tracker`](https://github.com/andrelsjunior/merge-tactics-tracker), [`wai-doi/merge-tactics-vue`](https://github.com/wai-doi/merge-tactics-vue) | Tier lists dynamiques, synergies, leaderboards Top 10k, suivi de placements via deltas de trophées sur l'API officielle Clash Royale. | Outils d'analyse passive (aucune boucle de jeu autonome). |
| **Bots Clash Royale SOTA** | [`sacha9214/clash-ai`](https://github.com/sacha9214/clash-ai), [`mcp-scrcpy-vision`](https://github.com/invidtiv/mcp-scrcpy-vision), [`scrcpy-mcp`](https://github.com/JuanCF/scrcpy-mcp) | Serveur `scrcpy` (flux H.264 30–60 FPS, latence ~20–50 ms), socket binaire d'injection d'inputs, YOLO temps réel + OpenCV ROIs. | Complexité d'intégration supérieure à `adb screencap` (`av`/`ffmpeg`). |
| **Bots Auto-battler RL SOTA (TFT)** | [`silverlight6/TFTMuZeroAgent`](https://github.com/silverlight6/TFTMuZeroAgent), [`MielPopsssssss/TFT_GOAT`](https://github.com/MielPopsssssss/TFT_GOAT), [`manhua-man/tft-bot`](https://github.com/manhua-man/tft-bot) | Moteur headless rapide (Rust/C++/Python), `PettingZoo`, `MaskablePPO` (action masking), `MuZero` (*self-play* + *frame stacking*), surrogate neuronal de combat. | Coût de fidélité simulateur élevé ; sensibilité extrême aux artefacts du simulateur (*reward hacking*). |
| **Contexte anti-triche / ToS** | Politique *Safe and Fair Play* Supercell & vagues de bans rapportées ([timesaver.gg](https://timesaver.gg/)) | Supercell sanctionne activement les bots tiers, scripts ADB et exploits de lobbies bots (bans définitifs et rollbacks leaderboard). | **Risque critique** sur tout compte principal si l'automatisation viole les CGU. |

---

## 2. Scorecard globale — Où se situe ton bot aujourd'hui ? (Évolution 2026-12-21)

| Domaine | N1 (Standard Web) | N2 (Avancé) | N3 (Stockfish / SOTA) | Verdict honnête (après Phases 1–3) |
|---|:---:|:---:|:---:|---|
| 1. Architecture & Ingénierie | 100 % | 100 % | ~80 % | Modulaire, **133/133 tests OK** (`21` suites), Git `main`, CI `.github/workflows/tests.yml`, `AsyncDecisionRunner`, `TransportBackend`, `ui_wait.py`. |
| 2. Transport Android (Capture & Input) | 100 % | 100 % | **~95 %** | **Quasi-SOTA** : `scrcpy` v5.0.1 H.264 (`50,8×` plus rapide), `wait_until()` événementiel sur 30 FPS (P0), ET **socket de contrôle binaire `control=true` (`INJECT_TOUCH_EVENT` 32 octets, drags 60 Hz smoothstep, `< 5 ms`, fallback shell/ADB)** (P1, à valider live avec P0). |
| 3. Vision par ordinateur (Perception) | 100 % | **100 %** | **~65 %** | SIFT rapide, étoiles alliées/ennemies, 22 templates récompenses, 5 modificateurs R1 sans bordure (`≤ 0,46` inter-corr), ET **pipeline P3 ONNX 0-tap livré** (`onnxruntime 1.32.0`, `UnitCropClassifier` batch `96×96` + `YoloBoardDetector` YOLOv8n/v11n `640×640` + `reconcile_state_with_perception` + `AutoDatasetCollector --collect-dataset` + Colab T4 notebook). Manquent uniquement les poids `.onnx` entraînés après collecte live. |
| 4. Modélisation des règles & Pool | 100 % | **100 %** | ~65 % | `PoolTracker` hypergéométrique + `eliminate_opponent` + gestion doublons + garde `3★` strict + **modificateurs R1 live + simu** (`invita_la_casa` `+3,03 troph/m z=+3,93`, `negocios_fructiferos` `+1,21 z=+2,24`). Manque belief state bayésien 3 adversaires. |
| 5. Stratégie, Économie & Recherche | 100 % | **100 %** | **~80 %** | **P4 Stockfish Brain promu par défaut (`ExpectimaxPlanner`)** : Surrogate neuronal `73` features (`91,03 %` W/L, `0,142 ms`/duel, biais symétrie `5,96e-08`) + recherche exacte de sous-ensembles `C(n,cap)` + liquidation banc mort + ICM 4 joueurs (`all_players_hp()`). Validé OOS `n=2 000` : **`+12,28` troph/m (`+2,52`, $z=+5,49$, `Top 2 = 71,7 %`, `Place = 1,993`)** en `mixed` et **`+11,36` (`+2,92`, $z=+6,11$)** en `league/HoF`. Manque RL (`MaskablePPO`/MuZero). |
| 6. Scouting & Placement tactique | 100 % | ~90 % | ~45 % | Scouting anti-morts + `PlacementSolver` avec **micro-sim 2D `8×5`**, pull-back immédiat `back`, swaps orientés rôle. Plafonne à cause du scout partiel (`1–2` noms vs YOLO complet) et du timing `scrcpy`. |
| 7. Simulateur & Calibration statistique | 100 % | **100 %** | **~75 %** | **`tournament_lab.py` validé Sim-to-Real** (`88,9 %` W/L, `MAE 0,99 PV`) + **Surrogate neuronal `models/combat_surrogate.npz` (`198 KB`, `91,03 %` W/L sur `10 758` duels inédits, `0,142 ms`/duel, `0,0` biais Side A)**. Reste Python pur (`51,6 lobbies/s`, pas encore Rust/C++). |
| 8. Optimisation / IA / Self-Play | 100 % | **95 %** | ~40 % | **CMA-ES 23 gènes** + Hall of Fame multi-cœurs validé ($z=+4,20$ holdout, $z=+2,92/+3,13$ OOS). Pas encore PBT co-évolutif multi-leaders ni RL profond. |
| 9. Télémétrie, Autopsie & Monitoring | 100 % | **100 %** | ~55 % | `rounds.jsonl` (avec `copies` par étape), `stats_report.py`, `autopsy_rounds.py` (EV), `calibrate_lab.py` (complétion par puissance), `cr_api_sync.py`. Pas de UI web temps réel. |
| 10. Résilience, Multi-device & Scalabilité | 100 % | ~80 % | ~20 % | `BotWatchdog` (`frozen_frame`/`stale_round`/`reconnect`), `--matches N` exact, `wm size reset` fiable, `scrcpy` fallback ADB. Pas de multi-instances ni recovery popups serveur. |
| 11. Humanisation / Anti-détection (audit) | — | 0 % | 0 % | **Totalement absent** (inputs linéaires/déterministes). Voir avertissement § 3.11. |

> **Constat actualisé** : le bot est désormais un **N2+ solide déjà partiellement N3** (`scrcpy` 50×, micro-sim 2D, CMA-ES promu OOS, simulateur calibré à `88,9%` W/L). Le saut **prototype → niveau « Stockfish »** ne passe plus par du bricolage de seuils : il repose sur **4 verrous structurels** détaillés en § 4 : (1) **synchronisation événementielle `wait_until()` sous `scrcpy`** (qui corrige immédiatement les `0` `fast-swipe` et `24` `bench full` du test live), (2) **YOLO nano ONNX** (perception 100% du plateau/banc/ennemis en 0 tap, fin définitive des dérives d'état), (3) **Surrogate neuronal `< 0,5 ms` + Expectimax/ICM multi-tours + Modificateurs R1**, et (4) **Moteur Rust (`PyO3`) ×200 + Ligue PBT / `MaskablePPO`**.

---

## 3. Checklist ultra-détaillée par pilier (actualisée)

### 3.1 Architecture & Qualité logicielle
- `[x]` **[N1]** Boucle *Sense-Think-Act* découplée (`bot.py`, `core/game_logic.py`, `core/board_state.py`, `core/strategy.py`, `core/adb_controller.py`).
- `[x]` **[N1]** CLI headless (`--no-search`, `--duration`, `--matches`, `--ruler`, `--planner`, `--transport`).
- `[x]` **[N1]** Configuration séparée (`config/unit_costs.py`, `traits.py`, `season_tier.json`, `rulers.py`, `quest_rewards.py`, `locales.py`).
- `[x]` **[N2]** Suite de tests automatisés (**133/133 tests OK**, 21 suites, `compileall` exit 0) + dépôt Git `main` + CI `.github/workflows/tests.yml`.
- `[x]` **[N2]** Bascule A/B live (`--planner {greedy,search,expectimax}`, `--transport {auto,scrcpy,adb}`).
- `[~]` **[N3]** `AsyncDecisionRunner` (`core/async_runner.py`) implémenté et testé, mais pas encore câblé dans la boucle live principale de `bot.py`.
- `[x]` **[N3]** Synchronisation UI événementielle (`core/ui_wait.py` + `ScrcpyController.wait_until()` sur le flux `scrcpy` 30 FPS remplaçant les `time.sleep()` fixes — **implémenté, 90/90 tests OK, prêt pour validation live 5 matchs**).
- `[ ]` **[N3]** Interface de monitoring web légère (état live, courbes EV, alerte templates/modificateurs inconnus).

---

### 3.2 Transport Android — Capture & Injection d'inputs
- `[x]` **[N1]** Connexion ADB automatique + `screencap -p` fallback.
- `[x]` **[N2]** `exec-out "screencap | gzip -1"`, `tap_and_screenshot()`, `swipe_and_screenshot()`, `tap_many()`, `run_tablet.py` (`wm size reset`).
- `[x]` **[N2]** ADB v37.0.4 (`Google.PlatformTools`) + `scrcpy` v5.0.1 + PyAV v19.1.0 opérationnels sur le PC.
- `[x]` **[N3]** **Flux `scrcpy` serveur H.264 headless (`core/scrcpy_controller.py`)** (`chmod 0444` Android 14 DCL, `12 Mbps`, `900×1600 @ 30fps`, **`50,8×` plus rapide** qu'ADB `screencap`, fallback ADB transparent).
- `[x]` **[N3]** **Shell ADB persistant** intégré (`16,1 ms`/commande vs `~220 ms` par spawn Windows `adb.exe`).
- `[x]` **[N3]** **Calibration des délais UI sous `scrcpy` (P0 livré)** : `wait_until()` événementiel branché sur achats, atterrissage banc + `fast-swipe`, `_sell_bench_unit`, `_identify_cell`, `scout_next_opponent`, `3* verify`, `star_swap`, `results_placement` et quêtes + dédup corridor orbes en vol (`tests/test_p0_ui_wait.py`). À valider sur 5 matchs live.
- `[x]` **[N3]** **Injection d'événements via le socket de contrôle binaire `scrcpy` (P1 livré)** : `control=true` + `send_device_meta=false` / `send_frame_meta=false` / `send_stream_meta=false`, paquets `INJECT_TOUCH_EVENT` 32 octets (`POINTER_ID_GENERIC_FINGER`), taps `< 5 ms`, drags multi-points 60 Hz *smoothstep* (pauses prise/dépose), drain asynchrone + fallback automatique `shell` → `ADB`. Validé sur loopback TCP (`tests/test_p1_binary_control.py`), prêt pour validation live.

---

### 3.3 Vision par ordinateur & Perception de l'état de jeu
- `[x]` **[N1]** Détection phases, shop (3 cartes + coût + `is_merge`), élixir, orbes, boutons.
- `[x]` **[N2]** SIFT parallèle (`ThreadPoolExecutor(3)`), chrono `deploy_time_ratio`, PV `1..10`, cases vides, `results_placement` `#1..#4`, `quest_icon`, `top_bar_matchup` anti-morts (`dead_slots`).
- `[x]` **[N2]** Lecture étoiles `1★..3★` alliées ET **barres rouges ennemies corrigées** (`is_enemy=True`, marge `6 px`, dominance argent).
- `[x]` **[N2]** Bibliothèque `templates/rewards/` enrichie (**22 templates**, dont `team_size.png`, `legendary_equipment_lance.png`, `equipment_harpoon/cloak/shield.png`, `trait_emblem_clan/goblin.png`) + protection anti-flash blanc réactive.
- `[x]` **[N2]** Helpers de coordonnées relatives (`to_normalized_point`, `scale_point`, `scale_rect`) et squelette `config/locales.py` (`es`/`en`/`fr`).
- `[x]` **[N2]** **Détection automatique des modificateurs R1 (P2 livré)** : `BoardReader.detect_modifier()` (5 templates hexagonaux indépendants de la langue dans `templates/modifiers/` : `negocios_fructiferos`, `invita_la_casa`, `bebida_monstruosa`, `orbes_por_doquier`, `el_banco_de_pandora` + SIFT fallback + auto-capture des futurs inconnus dans `debug_images/modifiers/unknown_*.png`). `templates/rulers/` à compléter au-delà de `dagger_duchess.png`.
- `[~]` **[N3]** **Pipeline ONNX 0-tap P3 livré (`core/yolo_vision.py`, `core/state_grounding.py`, `core/dataset_collector.py`, `ml/train_p3_models.py`, `ml/colab_train_p3.ipynb`, `onnxruntime 1.32.0`)** : architecture duale `UnitCropClassifier` (`96×96` batch `< 6 ms` CPU) + `YoloBoardDetector` (YOLOv8n/v11n `640×640`) + réconciliation ground-truth `state.copies`/`board_map` + scout 6/6 en 0 clic + collecteur auto-labellisé SIFT (`--collect-dataset`). **Reste à collecter 10–15 matchs live avec `--collect-dataset` et entraîner les poids `.onnx` en 3 min sur Colab T4.**
- `[ ]` **[N3]** **OCR léger ONNX** (modificateurs, noms/PV, multi-langues `es/en/fr` sans templates rigides).
- `[ ]` **[N3]** Lecture de l'**inventaire d'équipements** (quels items sont possédés et sur quelle troupe les glisser).

---

### 3.4 Modélisation des règles, Économie & Pool partagé
- `[x]` **[N1]** Tables Saison 12 alignées (29 troupes, coûts, traits, seuils `2/4/6`, `LOCKED_TROOPS`, `fetch_tier_list.py`).
- `[x]` **[N2]** **`PoolTracker` hypergéométrique exact** + `eliminate_opponent()` + `prune_stale_opponents()`.
- `[x]` **[N2]** Gestion des **doublons 0-synergie sur le plateau** (`_duplicate_board_hexes()`, `excess_sell_bench`, `sold(..., keep_3star=True)`), protection visuelle des `2★/3★` sur banc, et blocage strict de la 5e copie morte sur `3★`.
- `[x]` **[N2]** Cycle économique `spear_goblin` (`+2` profit pur) et `merge_sell`.
- `[x]` **[N2]** **Modificateurs de ligue (P2 livré & validé en simu)** : `config/modifiers.py` câblé dans `DeployPlanner`, `TurnSearchPlanner`, `bot.py` (`rounds.jsonl`/`matches.log`) et `sim/tournament_lab.py`. Validation appariée `n = 1 000` seeds fraîches : **`invita_la_casa` `+3,03 troph/m` (`Top 2 : 57,3 % → 63,6 %`, $z = +3,93$)** et **`negocios_fructiferos` `+1,21 troph/m` (`Top 2 : 58,2 % → 60,7 %`, $z = +2,24$)**.
- `[ ]` **[N3]** **Belief state bayésien sur les 3 adversaires vivants** (suivi continu des 3 plateaux + estimation d'élixir/synergies adverses, libération exacte à chaque KO).
- `[ ]` **[N3]** Détection automatique de dérive de patch (alerte si `calibrate_lab.py` dévie > 15 % sur 15 manches).

---

### 3.5 Stratégie, Décision & Recherche intra-tour
- `[x]` **[N1]** Stratégie *merge-first*, composition cible, gestion quêtes.
- `[x]` **[N2]** Courbe **Roi Royal** + exception anti-**Duchesse des Dagues** R1 + profils multi-leaders de base (`barbarian_king`, `spirit_empress`, `dagger_duchess`).
- `[x]` **[N2]** **Priorité `0` absolue `3★`/`4★`**, `dead_copy_gate`, interdiction Tier D `royal_ghost`, denial 1v1 tranché définitivement (`enable_denial=False`, `n=2 000`).
- `[x]` **[N2]** **`TurnSearchPlanner` v2 + `GEN1_CMA_WEIGHTS`** (`+10,11` troph/m, `Top2 = 67,4%` sur `2 000` seeds fraîches, $z = +2,92$ `mixed` / $z = +3,13$ `league`).
- `[x]` **[N2]** Quêtes contextuelles (`round_num`, `hp`) et `core/beam_search.py` (base validée non-régressive sur `2 000` seeds).
- `[x]` **[N3]** **Expectimax + Surrogate neuronal `< 0,5 ms` (`core/expectimax_planner.py`, `core/combat_surrogate.py`, promu par défaut)** : sélection exacte de lineup `C(n, cap) ≤ 84` contre les adversaires vivants du lobby (`select_optimal_field`, `4,09 ms`), liquidation de banc mort guidée par le surrogate (`choose_bench_liquidation`), choix optimal de victime de vente (`choose_sell_victim`), et régulation adaptative `hold/roll` sur `base_p` calibré. Bat `GEN1_CMA_WEIGHTS + TurnSearchPlanner` hors-échantillon (`n=2 000` × 2) : **`+2,52 ± 0,90` ($z = +5,49$, `Top 2 = 71,7 %`)** en `mixed` et **`+2,92 ± 0,94` ($z = +6,11$, `Top 1 = 38,0 %`)** en `league/HoF`.
- `[x]` **[N3]** **ICM / Équité de tournoi 4 joueurs (`core/icm.py` + `BoardReader.all_players_hp()`)** : équité exacte Malmuth-Harville sur `{+30, +15, -10, -25}`, lecture `< 2 ms` des PV des 4 joueurs dans la barre haute (loggée `all_hps` dans `rounds.jsonl`), détection `bubble_survival`, `ko_risk` et retenue All-In en avance sûre (`icm_safe_lead_restraint`).
- `[ ]` **[N3]** **Pivots dynamiques souples** pilotés par la contestation réelle du pool (abandonner un plan contesté dès R3) + **affectation optimale des équipements** sur le meilleur carry (et non aléatoire).
- `[ ]` **[N3]** **Politique apprise (RL)** : `MaskablePPO` (action masking dynamique) ou **Stochastic MuZero** avec *frame stacking*.

---

### 3.6 Scouting & Placement tactique
- `[x]` **[N1]** Placement de base par rôle.
- `[x]` **[N2]** **Scouting live R4+ anti-morts** (`top_bar_matchup` rejette les portraits éliminés) + budget temps serré R5/R6.
- `[x]` **[N2]** **Swaps orientés rôle** (`star_swap` tanks devant / ranged derrière) + **pull-back immédiat** si un `value_swap` place un `back` en `row 0–1` + retrait automatique des doublons plateau.
- `[x]` **[N3]** **Placement par micro-simulation 2D (`8×5`)** (`simulate_layout_2d` / `solve_placement_sim` dans `core/placement_solver.py`, branché dans `BoardManager`).
- `[x]` **[N2]** **Cause racine `hex(2,0)` / `hex(2,4)` résolue (P1)** : `HEALTH_BAR_TO_BODY_DY` recalibré `90 → 128 px` sur 9 barres réelles loggées (`bar=(209,1050)` était en réalité `row 3 col 0`, pas `row 2 col 0` ! `100 %` des 9 barres réelles mappent désormais sur le vrai hexagone) + drags binaires 60 Hz *smoothstep*. À confirmer sur 5 matchs live.
- `[ ]` **[N3]** **Scouting 100 % passif en 0 tap via YOLO** sur les 3 adversaires vivants + **Anti-scout / Juke en finale 1v1** (déplacer carry/assassins dans les 3 dernières secondes).

---

### 3.7 Simulateur & Validation statistique
- `[x]` **[N2]** **`sim/tournament_lab.py`** unifié, sans biais Side A, RNG par flux, mémoïsation `lru_cache` (`51,6 lobbies/s`), porte statistique stricte $|z| \ge 2,5$ sur `n ≥ 1 500–2 000`.
- `[x]` **[N2]** **Calibration Sim-to-Real validée (`utils/calibrate_lab.py`)** avec complétion des scouts partiels par partition exacte de `enemy_power` : **`88,9%` W/L (`8/9`), `MAE = 0,99 PV`, `biais = -0,34 PV`** en Phase 2 (`33` manches réelles cumulées).
- `[ ]` **[N3]** **Cœur simulateur compilé en Rust (`PyO3` / `maturin`) ou Cython** : passer de `51,6 lobbies/s` à **`5 000–20 000 lobbies/s`** (`×100–×400`).
- `[x]` **[N3]** **Surrogate neuronal de combat (`models/combat_surrogate.npz`, `198 KB`, `0,142 ms`/duel)** : MLP résiduel pur NumPy (`219 → 160 → 80 → 2`, `73` features par équipe incluant identités individuelles des 29 troupes + banque méta 8 prototypes/manche R1–R8), entraîné sur `71 714` combats uniques (`121 912` exemples symétriques), **`91,03 %` W/L** sur `10 758` duels inédits (`brier = 0,0623`, `MAE = 0,850`), biais Side A exact **`5,96e-08`**.

---

### 3.8 Optimisation automatique & Self-Play
- `[x]` **[N2]** `sim/self_play.py` multi-cœurs (`23` gènes) + `sim/hall_of_fame.json` (`gen0` → `gen1_es_1797868765`).
- `[x]` **[N3]** **Optimiseur CMA-ES (`SimpleCMAES`)** ayant promu **`gen1`** à **$z = +4,20$** en holdout (`n=1 500`) et confirmé à **$z = +2,92$ (`mixed`) / $z = +3,13$ (`league`)** sur `n=2 000` seeds totalement fraîches.
- `[ ]` **[N3]** **Ligue co-évolutive (PBT + Exploiter Agents multi-leaders)** (Roi Barbare, Impératrice Spirituelle, Duchesse des Dagues) et **RL (`MaskablePPO` / MuZero)** sur cœur Rust.

---

### 3.9 Télémétrie, Autopsie & Observabilité
- `[x]` **[N2]** `utils/stats_report.py`, `logs/rounds.jsonl` (avec `copies` par étape), `utils/autopsy_rounds.py` (`TOP 3 ERREURS EV`), `utils/calibrate_lab.py`, `utils/cr_api_sync.py`.
- `[~]` **[N2]** Volume live : **~15 matchs** aujourd'hui (**33 manches calibrées**), cap vers **30 matchs propres post-fix `scrcpy`** (`Top 2 ≥ 65–70 %`, classement `#1..#4` = `100 %`).
- `[ ]` **[N3]** Dashboard web temps réel + recoupement automatique API Clash Royale (`CR_API_TOKEN`) post-match.

---

### 3.10 Résilience, Exploitation & Déploiement
- `[x]` **[N2]** `BotWatchdog` (`frozen_frame`, `stale_round`, `reconnect`/`stop`), `run_tablet.py` (`wm size reset`), `--matches N` exact, CI GitHub Actions prête.
- `[~]` **[N2]** Reprise sur popups serveur / maintenance / déconnexion Wi-Fi / relance app Clash Royale non encore automatisée ; dépôt Git local prêt à être poussé sur GitHub privé (`gh repo create`).
- `[ ]` **[N2]** Support multi-appareils / multi-instances en parallèle (A/B live simultané).

---

### 3.11 Humanisation, Sécurité & Conformité ToS *(Audit factuel)*
> [!WARNING]
> Automatiser Clash Royale viole les **Conditions d'Utilisation / Safe and Fair Play Policy** de Supercell (risque de ban permanent). Ce bloc documente factuellement l'écart technique sans inciter à contourner un anti-triche.

- `[ ]` **[Audit]** Coordonnées déterministes sans bruit spatial ni trajectoires courbes (Bézier / Fitts) ni entropie de pauses/sessions.
- `[x]` **[Bonne pratique]** Utilisation sur compte de test isolé recommandée.

---

## 4. Passer du prototype au niveau « Stockfish » — Les 7 percées architecturales

Pour franchir le mur entre « très bon bot heuristique » et **moteur quasi-optimal niveau Stockfish**, voici les 7 chantiers à plus fort levier (ordonnés par impact réel sur le winrate) :

1. **Synchronisation UI événementielle (`wait_until`) + Socket de contrôle binaire `scrcpy`**
   - *Problème actuel* : `scrcpy` capture en `5–22 ms`, mais le bot utilise encore des `time.sleep()` fixes calibrés pour la lenteur d'ADB (`737 ms`), causant `0` `fast-swipe` et `24` `bench full` sur 5 matchs.
   - *Solution Stockfish* : remplacer tous les `sleep` post-action par **`wait_until(predicate, timeout_s=0.65, poll_s=0.03)`** sur le flux `scrcpy` 30 FPS (ex. attendre que l'élixir change, que le panneau d'unité apparaisse, que la ligne dorée `#1..#4` apparaisse), puis activer **`control=true`** dans `scrcpy-server` (injection binaire `INJECT_TOUCH_EVENT` `< 5 ms`, drags multi-étapes fluides qui éliminent les échecs `hex(2,0)`).
   - *Impact* : rétablit immédiatement **100 % des ventes `fast-swipe`**, divise par **3×** le temps d'achat/vente, et rend `max_cycle_buys = 7` de `gen1` réellement exploitable en R5/R6.

2. **Perception 100 % passive en 0 tap via YOLO nano ONNX (`< 10 ms`)**
   - *Problème actuel* : le bot est « à moitié aveugle » — il doit cliquer sur ses propres unités (`_identify_cell`) pour connaître son plateau/banc, et ne nomme que `1–2` ennemis sur `6` en scout. Conséquence : dérives de `state.copies`, doublons détectés tard, `calibrate_lab.py` contraint de deviner les `4–5` ennemis manquants.
   - *Solution Stockfish* : fine-tuner un **YOLOv8n / YOLOv11n exporté en ONNX** (`onnxruntime` CPU, `< 10 ms`/frame) sur ~300–500 frames de nos propres parties (`900×1600`) + datasets Roboflow. En **1 passe = 0 tap**, on lit **100 % de notre plateau, de notre banc, des 3 plateaux adverses et des étoiles**.
   - *Impact* : **zéro dérive d'état** (*ground-truth state grounding*), `PoolTracker` Blackjack à **100 % d'information observable**, et `PlacementSolver` micro-sim 2D alimenté par le vrai board adverse complet !

3. **Détection & exploitation des Modificateurs de Ligue (R1) + Équipements**
   - *Constat* : nos `10` captures `debug_images/modifiers/r1_*.png` montrent que le modificateur apparaît en grand, centré et net en R1 (ex. *Negocios Fructíferos* : `+1 élixir` par vente au tour suivant).
   - *Solution Stockfish* : classifier le badge central R1 (`templates/modifiers/` + OCR), passer `state.modifier` au `TurnSearchPlanner` et au `tournament_lab.py`, et activer des politiques spécialisées (ex. sous *Negocios Fructíferos*, acheter/vendre agressivement tous les `cycle` 2-coûts à coût net **0** pour roller quasi gratuitement !). Idem pour **équiper volontairement le bon carry `2★/3★`** au lieu de subir l'affectation par défaut.

4. **Surrogate neuronal de combat (`< 0,5 ms`) + Expectimax / MCTS intra-tour**
   - *Problème actuel* : `TurnSearchPlanner` décide à horizon 1 (carte par carte) et `BeamSearch` reste bridé par la vitesse de l'évaluateur Python.
   - *Solution Stockfish* : entraîner un petit réseau **DeepSets / Transformer léger (ONNX, `< 0,5 ms`)** sur `200 000` combats de notre `tournament_lab.py` calibré (en entrée : multiset `(unit_id, star, traits, row)` des deux camps → sortie : `(P(win), E[hp_loss])`). Brancher ce surrogate dans un **Expectimax / Beam Search profondeur 3–4** (`< 40 ms`) qui compare *exactement* : acheter maintenant vs vendre 1 unité pour roller vs économiser pour la manche suivante.

5. **ICM / Équité de tournoi (`Top 2` vs `Top 1`) & Belief State 4 joueurs**
   - *Constat* : la barre supérieure affiche en permanence les **PV exacts des 4 joueurs**. Jouer à `1 HP` quand deux adversaires sont à `2 HP` (objectif : survivre 1 round = Top 2 assuré) n'appelle pas la même décision que jouer à `7 HP` contre un seul adversaire à `8 HP` (objectif : greedy `3★` pour Top 1).
   - *Solution Stockfish* : lire les PV des 3 adversaires en `1 ms` dans la barre haute → calculer l'équité de trophées attendue (*ICM*) pour piloter dynamiquement `all_in`, le `reserve`, et les **pivots de comp** dès R3 si un trait est contesté par 2 adversaires.

6. **Moteur simulateur Rust (`PyO3` / `maturin`) ×200 + Ligue PBT / `MaskablePPO`**
   - *Constat* : `tournament_lab.py` tourne à `51,6 lobbies/s` en Python pur. C'est suffisant pour 23 gènes CMA-ES (`5 min`), mais trop lent pour du RL ou de la co-évolution profonde.
   - *Solution Stockfish* : réécrire le noyau de combat + shop (`simulate_battle` + boucle lobby) en **Rust exposé via `PyO3`** (`~10 000 lobbies/s`, bit-for-bit testé contre Python), puis entraîner une politique **`MaskablePPO` / MuZero** contre une ligue **PBT + Exploiters multi-leaders** (Roi Royal, Roi Barbare, Impératrice Spirituelle, Duchesse des Dagues).

7. **Contre-placement dynamique & Anti-scout (Juke) en finale 1v1**
   - Avec `scrcpy` + YOLO (0 tap), lire la formation exacte du finaliste en `0,3 s`, calculer le placement optimal dans `simulate_layout_2d()` en `25 ms`, et exécuter les 1–2 swaps gagnants (dodge AoE / snipe carry par Assassin) dans les **3–4 dernières secondes** du chrono pour empêcher toute réponse humaine.

---

## 5. Plan d'action priorisé (Prochaines étapes concrètes)

| Priorité | Chantier | Effort | Gain attendu | Critère de validation (« Done ») |
|---|---|---|---|---|
| **P0 — Immédiat** | **Corriger les timings `scrcpy` avec `wait_until()`** (`fast-swipe`, `_sell_bench_unit`, `tap_and_screenshot`, `_identify_cell`, `results_placement`, dédup orbes + `legendary_equipment_lance.png`). | Faible (`1–2 h`) | **Débloque immédiatement le vrai potentiel de `scrcpy` + `gen1`** (rétablit `~40%` de ratio ventes et `0` `bench full` artificiel). | Sur 5 matchs `scrcpy` : `fast-swipe > 0`, `sells ≥ 6/m`, `bench full ≤ 2`, `results_placement = 100%`, **Top 2 ≥ 60%**. |
| **P1 — Très élevé** | **Injection binaire `scrcpy` (`control=true`) + débogage définitif `hex(2,0)`**. | Moyen (`0,5 j`) | Drags `< 5 ms` fluides, **`0` `star swap FAILED`**, tours R5/R6 ultra-rapides (`max_cycle_buys=7`). | `0` échec `star swap` sur 10 matchs consécutifs. |
| **P2 — Très élevé** | **Détection Modificateurs R1** (à partir de nos 10 captures `debug_images/modifiers/`, dont *Negocios Fructíferos*) + politiques adaptatives & affectation équipements. | Moyen (`1 j`) | Gain EV massif sur les matchs à modificateurs économiques/plateau. | Modificateur logué dans `rounds.jsonl` sur `≥ 90%` des matchs + gains validés en simu. |
| **P3 — Transformation Stockfish** | **YOLO nano ONNX (`< 10 ms`, 0 tap)** sur notre plateau + banc + ennemis → **zéro dérive d'état** + scout 100 % complet. | Élevé (`2–3 j`) | Supprime définitivement le plafond SIFT, débloque `PoolTracker` 100 % exact et `PlacementSolver` complet. | `mAP50 ≥ 95%` sur captures réelles, `exact_scout = 100%` dans `calibrate_lab.py`. |
| **P4 — Transformation Stockfish** | **Surrogate neuronal (`0,142 ms`, `91,03 %`) + Expectimax + ICM 4 joueurs** — **TERMINÉ & PROMU PAR DÉFAUT**. | Livré | **Validé OOS (`n=2 000` × 2)** : `mixed` **`+2,52` ($z=+5,49$, `Top 2 = 71,7 %`, `Place = 1,993`)**, `league/HoF` **`+2,92` ($z=+6,11$)**. | Critère $z \ge +3,0$ largement dépassé (`133/133` tests OK). |
| **P5 — Industrialisation** | **Noyau simulateur Rust (`PyO3`) ×200 + Ligue PBT / `MaskablePPO` multi-leaders** + push repo GitHub privé (`gh`). | Très élevé (`4–7 j`) | Exploration ×200, politique généraliste quasi-inexploitable. | Bat `Hall of Fame` avec **$z \ge +3,0$**, **Top 2 ≥ 70 %** sur 30 matchs live. |

---

## 6. Sources principales consultées
- Dépôt upstream *Merge Tactics* : [AdriaGual/merge-tactics-bot](https://github.com/AdriaGual/merge-tactics-bot)
- Trackers & planners communautaires : [mergetacticsbuild.com](https://mergetacticsbuild.com/), [andrelsjunior/merge-tactics-tracker](https://github.com/andrelsjunior/merge-tactics-tracker), [wai-doi/merge-tactics-vue](https://github.com/wai-doi/merge-tactics-vue)
- Datasets Computer Vision / YOLO : [Roboflow Universe — Merge Tactics](https://universe.roboflow.com/)
- Streaming `scrcpy` & vision Clash Royale : [sacha9214/clash-ai](https://github.com/sacha9214/clash-ai), [invidtiv/mcp-scrcpy-vision](https://github.com/invidtiv/mcp-scrcpy-vision), [JuanCF/scrcpy-mcp](https://github.com/JuanCF/scrcpy-mcp)
- RL Auto-battlers (TFT) : [silverlight6/TFTMuZeroAgent](https://github.com/silverlight6/TFTMuZeroAgent), [MielPopsssssss/TFT_GOAT](https://github.com/MielPopsssssss/TFT_GOAT), [manhua-man/tft-bot](https://github.com/manhua-man/tft-bot)
- Mécaniques & politique anti-triche : [Clash Royale Wiki — Merge Tactics](https://clashroyale.fandom.com/wiki/Merge_Tactics), [timesaver.gg (crackdown bots Supercell)](https://timesaver.gg/)
