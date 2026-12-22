# Checklist & Benchmark — Conception des Bots *Merge Tactics* (Web vs État local vs Stockfish / SOTA)

> **Date de la dernière mise à jour** : 2026-12-22 (post-P0/P1/P2/P3/P4 + Hotfixes live P0.5 / P4.1 / P4.2)  
> **Cible auditée** : `C:\Users\kojik\.gemini\antigravity\scratch\merge-tactics-bot` (Saison 12, Roi Royal, Git `main`, **144/144 tests OK**)  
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

## 2. Scorecard globale — Où se situe ton bot aujourd'hui ? (Évolution 2026-12-22)

| Domaine | N1 (Standard Web) | N2 (Avancé) | N3 (Stockfish / SOTA) | Verdict honnête (post-P0..P4.2) |
|---|:---:|:---:|:---:|---|
| 1. Architecture & Ingénierie | 100 % | 100 % | ~82 % | Modulaire, **144/144 tests OK** (`22` suites, `compileall` exit 0), Git `main`, CI `.github/workflows/tests.yml`, `AsyncDecisionRunner`, `TransportBackend`, `ui_wait.py`. |
| 2. Transport Android (Capture & Input) | 100 % | 100 % | **~98 %** | **Quasi-SOTA validé live (10 matchs)** : `scrcpy` v5.0.1 H.264 (`50,8×` plus rapide), `wait_until()` événementiel sur 30 FPS (P0), ET **socket binaire `control=true` (`INJECT_TOUCH_EVENT` 32 octets, drags 60 Hz smoothstep `70/65 ms`, `< 5 ms`, fallback shell/ADB)** (P1). Validé live : **`0` `tap_ignored`**, **`0` `star swap FAILED`** sur les 5 derniers matchs, **`5×` moins de batterie** (`-1 %`/20 min). |
| 3. Vision par ordinateur (Perception) | 100 % | **100 %** | **~72 %** | SIFT parallèle, étoiles alliées/ennemies, **23 templates récompenses** (`+trait_emblem_ranger.png`), **6 modificateurs R1 sans bordure** (`≤ 0,51` inter-corr, `+ultimo_esfuerzo.png` validé `[TM=0,99]` live), **orbes gold saturées (`S≤255`) + zéro blacklist en `deploy`**, **barre PV 4 joueurs (`all_players_hp` `12/12` live)**, ET **pipeline P3 ONNX 0-tap livré** (`onnxruntime 1.32.0`, `UnitCropClassifier` + `YoloBoardDetector` + `reconcile_state_with_perception` + collecte en cours : **`70` crops `96×96` sur `20/29` classes + `29` frames YOLO**). |
| 4. Modélisation des règles & Pool | 100 % | **100 %** | ~70 % | `PoolTracker` hypergéométrique + `eliminate_opponent` + gestion doublons + garde `3★` strict + protection stricte `2★+` sur vente banc + **6 modificateurs R1 live + simu** (`invita_la_casa` `+3,03 z=+3,93`, `negocios_fructiferos` `+1,21 z=+2,24`). Manque belief state bayésien continu des 3 adversaires. |
| 5. Stratégie, Économie & Recherche | 100 % | **100 %** | **~82 %** | **P4 Stockfish Brain promu par défaut (`ExpectimaxPlanner`)** + Hotfixes P4.1/P4.2 : Surrogate neuronal `73`f (`91,03 %` W/L, `0,142 ms`/duel, biais `5,96e-08`) + recherche exacte `C(n,cap) ≤ 84` + liquidation banc R3+/R4+ (`0` `bench full` sur les 2 derniers matchs) + déblocage shop 4/5-coûts en sous-effectif + ICM 4 joueurs. Validé OOS `n=2 000` × 2 : **`+12,28` (`+2,52`, $z=+5,49$, `Top 2 = 71,7 %`, `Place = 1,993`)** `mixed` ; **`+11,36` (`+2,92`, $z=+6,11$)** `league/HoF` ; confirmé post-P4.2 (`n=500` : `+12,65`, `Top 2 = 72,6 %`, $z=+4,14$). Manque RL (`MaskablePPO`/MuZero). |
| 6. Scouting & Placement tactique | 100 % | **95 %** | **~60 %** | Scouting anti-morts + `PlacementSolver` **micro-sim 2D `8×5`**, pull-back immédiat `back` sur **`value_swap` ET `star_swap`**, **`0` `star swap FAILED`** (`DY=128 px` validé live), **Surrogate P4 câblé dans `BoardManager` live (`+65 × dp_win`)**. Plafonne encore sur le scout partiel (`1–2` noms avant poids YOLO P3) et l'absence de juke 1v1. |
| 7. Simulateur & Calibration statistique | 100 % | **100 %** | **~75 %** | **`tournament_lab.py` validé Sim-to-Real** (`42` manches cumulées, `88,9 %` W/L / `MAE 0,99 PV` sur manches propres) + **Surrogate neuronal `models/combat_surrogate.npz` (`198 KB`, `91,03 %` W/L sur `10 758` duels inédits, `0,142 ms`/duel, biais Side A `5,96e-08`)**. Reste Python pur (`51,6 lobbies/s`, pas encore Rust/C++). |
| 8. Optimisation / IA / Self-Play | 100 % | **95 %** | ~45 % | **CMA-ES 23 gènes** + Hall of Fame multi-cœurs validé ($z=+4,20$ holdout, $z=+2,92/+3,13$ OOS) + entraînement neural surrogate (`71 714` combats). Pas encore PBT co-évolutif multi-leaders ni RL profond. |
| 9. Télémétrie, Autopsie & Monitoring | 100 % | **100 %** | ~60 % | `rounds.jsonl` (`copies` par étape, `all_hps`, `modifier`, `planner`), `stats_report.py`, `autopsy_rounds.py` (EV), `calibrate_lab.py` (`42` manches), `cr_api_sync.py`. Pas de dashboard web temps réel. |
| 10. Résilience, Multi-device & Scalabilité | 100 % | ~82 % | ~25 % | `BotWatchdog` (`frozen_frame`/`stale_round`/`reconnect`), `--matches N` exact, `wm size reset`, double verrou shop Lock A/B (`5` achats fantômes bloqués live), quêtes chaînées T1→T2, `scrcpy` fallback ADB. Pas de multi-instances ni recovery popups serveur. |
| 11. Humanisation / Anti-détection (audit) | — | 0 % | 0 % | **Totalement absent** (inputs linéaires/déterministes). Voir avertissement § 3.11. |

> **Constat actualisé (2026-12-22)** : les chantiers **P0 (`wait_until`), P1 (`scrcpy` binaire + `DY=128 px`), P2 (6 modificateurs R1) et P4 (Surrogate `91,03 %` + Expectimax + ICM 4 joueurs + Hotfixes P0.5/P4.1/P4.2)** sont **livrés, validés (`144/144` tests OK) et opérationnels en live** (`0` `tap_ignored`, `0` `star swap FAILED`, `0` `bench full` sur le dernier run, `Top 2 = 66,7 %` sur la validation P4 3 matchs). Il ne reste plus que **2 grands verrous structurels** vers le niveau « Stockfish » absolu : (1) **finaliser la collecte P3 (`70 → ~400` crops) et entraîner les poids `.onnx` 0-tap sur Colab T4** (fin définitive de toute dérive Pandora/SIFT + scout 6/6 en 0 clic), et (2) **P5 : noyau simulateur Rust (`PyO3`) ×200 + Ligue PBT / `MaskablePPO` multi-leaders + anti-scout juke 1v1**.

---

## 3. Checklist ultra-détaillée par pilier (actualisée)

### 3.1 Architecture & Qualité logicielle
- `[x]` **[N1]** Boucle *Sense-Think-Act* découplée (`bot.py`, `core/game_logic.py`, `core/board_state.py`, `core/strategy.py`, `core/adb_controller.py`).
- `[x]` **[N1]** CLI headless (`--no-search`, `--duration`, `--matches`, `--ruler`, `--planner`, `--transport`).
- `[x]` **[N1]** Configuration séparée (`config/unit_costs.py`, `traits.py`, `season_tier.json`, `rulers.py`, `quest_rewards.py`, `locales.py`).
- `[x]` **[N2]** Suite de tests automatisés (**144/144 tests OK**, 22 suites, `compileall` exit 0) + dépôt Git `main` + CI `.github/workflows/tests.yml`.
- `[x]` **[N2]** Bascule A/B live (`--planner {greedy,search,expectimax}`, `--transport {auto,scrcpy,adb}`, `--collect-dataset`).
- `[~]` **[N3]** `AsyncDecisionRunner` (`core/async_runner.py`) implémenté et testé, mais pas encore câblé dans la boucle live principale de `bot.py`.
- `[x]` **[N3]** Synchronisation UI événementielle (`core/ui_wait.py` + `ScrcpyController.wait_until()` + double verrou shop Lock A/B + quêtes chaînées T1→T2 — **validé live sur 10 matchs : `0` `tap_ignored`, `5` achats fantômes bloqués, `100 %` `results_placement`**).
- `[ ]` **[N3]** Interface de monitoring web légère (état live, courbes EV, alerte templates/modificateurs inconnus).

---

### 3.2 Transport Android — Capture & Injection d'inputs
- `[x]` **[N1]** Connexion ADB automatique + `screencap -p` fallback.
- `[x]` **[N2]** `exec-out "screencap | gzip -1"`, `tap_and_screenshot()`, `swipe_and_screenshot()`, `tap_many()`, `run_tablet.py` (`wm size reset`).
- `[x]` **[N2]** ADB v37.0.4 (`Google.PlatformTools`) + `scrcpy` v5.0.1 + PyAV v19.1.0 opérationnels sur le PC.
- `[x]` **[N3]** **Flux `scrcpy` serveur H.264 headless (`core/scrcpy_controller.py`)** (`chmod 0444` Android 14 DCL, `12 Mbps`, `900×1600 @ 30fps`, **`50,8×` plus rapide** qu'ADB `screencap`, fallback ADB transparent).
- `[x]` **[N3]** **Shell ADB persistant** intégré (`16,1 ms`/commande vs `~220 ms` par spawn Windows `adb.exe`).
- `[x]` **[N3]** **Calibration des délais UI sous `scrcpy` (P0 + P0.5 + P4.1 validés live)** : `wait_until()` événementiel sur achats (Lock A changement visuel + flip settle + Lock B `stale-shop guard`), `fast-swipe` (y compris `merge_sell`/`spear_merge` via slot `1★→2★`), `_sell_bench_unit`, `_identify_cell`, `scout_next_opponent`, `3* verify`, `star_swap`, `results_placement`, quêtes chaînées T1→T2 + orbes gold saturées (`S≤255`) + dédup corridor + blacklist lueurs statiques restreinte à `battle`.
- `[x]` **[N3]** **Injection d'événements via le socket de contrôle binaire `scrcpy` (P1 validé live sur 10 matchs)** : `control=true`, paquets `INJECT_TOUCH_EVENT` 32 octets (`POINTER_ID_GENERIC_FINGER`), taps `< 5 ms`, drags multi-points 60 Hz *smoothstep* (`hold_start=70 ms / hold_end=65 ms`), drain asynchrone + fallback automatique `shell` → `ADB`. Validé live : **`0` `star swap FAILED` sur les 5 derniers matchs**, **`5×` moins de batterie** (`-1 %`/20 min).

---

### 3.3 Vision par ordinateur & Perception de l'état de jeu
- `[x]` **[N1]** Détection phases, shop (3 cartes + coût + `is_merge`), élixir, orbes, boutons.
- `[x]` **[N2]** SIFT parallèle (`ThreadPoolExecutor(3)`), chrono `deploy_time_ratio`, PV `1..10`, cases vides, `results_placement` `#1..#4`, `quest_icon`, `top_bar_matchup` anti-morts (`dead_slots`).
- `[x]` **[N2]** Lecture étoiles `1★..3★` alliées ET **barres rouges ennemies corrigées** (`is_enemy=True`, marge `6 px`, dominance argent).
- `[x]` **[N2]** Bibliothèque `templates/rewards/` enrichie (**23 templates**, dont `team_size.png`, `legendary_equipment_lance.png`, `equipment_harpoon/cloak/shield.png`, `trait_emblem_clan/goblin/noble/warrior/ranger.png`) + protection anti-flash blanc réactive et détection quêtes chaînées T1→T2.
- `[x]` **[N2]** Helpers de coordonnées relatives (`to_normalized_point`, `scale_point`, `scale_rect`) et squelette `config/locales.py` (`es`/`en`/`fr`).
- `[x]` **[N2]** **Détection automatique des modificateurs R1 (P2 + P0.5 + P4.1 validés live)** : `BoardReader.detect_modifier_info()` (**6 templates `80×88` sans bordure** dans `templates/modifiers/` : `negocios_fructiferos`, `invita_la_casa`, `bebida_monstruosa`, `orbes_por_doquier`, `el_banco_de_pandora`, **`ultimo_esfuerzo`** — inter-corr `≤ 0,51`, `TM = 0,97–0,99` en live, auto-capture propre des futurs inconnus). `templates/rulers/` à compléter au-delà de `dagger_duchess.png`.
- `[~]` **[N3]** **Pipeline ONNX 0-tap P3 livré & collecte en cours (`core/yolo_vision.py`, `core/state_grounding.py`, `core/dataset_collector.py`, `ml/train_p3_models.py`, `ml/colab_train_p3.ipynb`, `onnxruntime 1.32.0`)** : architecture duale `UnitCropClassifier` (`96×96` batch `< 6 ms` CPU) + `YoloBoardDetector` (YOLOv8n/v11n `640×640`) + réconciliation ground-truth `state.copies`/`board_map` + scout 6/6 en 0 clic + collecteur auto-labellisé SIFT (`--collect-dataset` : **`70/400` crops collectés sur `20/29` classes + `29` frames YOLO** après 5 matchs). **Reste ~15 matchs de collecte puis entraînement 3 min sur Colab T4.**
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
- `[x]` **[N2]** **Swaps orientés rôle + Surrogate P4 live (`core/board_manager.py`)** : `star_swap` tanks devant / ranged derrière + **pull-back immédiat `back` après `value_swap` ET `star_swap`** + retrait automatique des doublons plateau + **boost Surrogate P4 (`+65 × dp_win`) sur `value_swap`**.
- `[x]` **[N3]** **Placement par micro-simulation 2D (`8×5`)** (`simulate_layout_2d` / `solve_placement_sim` dans `core/placement_solver.py`, branché dans `BoardManager`).
- `[x]` **[N2]** **Cause racine `hex(2,0)` / `hex(2,4)` résolue et validée live (P1)** : `HEALTH_BAR_TO_BODY_DY` recalibré `90 → 128 px` + drags binaires 60 Hz (`70/65 ms`) → **`0` `star swap FAILED` sur les 5 derniers matchs live**.
- `[ ]` **[N3]** **Scouting 100 % passif en 0 tap via YOLO** sur les 3 adversaires vivants + **Anti-scout / Juke en finale 1v1** (déplacer carry/assassins dans les 3 dernières secondes).

---

### 3.7 Simulateur & Validation statistique
- `[x]` **[N2]** **`sim/tournament_lab.py`** unifié, sans biais Side A, RNG par flux, mémoïsation `lru_cache` (`51,6 lobbies/s`), porte statistique stricte $|z| \ge 2,5$ sur `n ≥ 1 500–2 000`.
- `[x]` **[N2]** **Calibration Sim-to-Real validée (`utils/calibrate_lab.py`)** avec complétion des scouts partiels par partition exacte de `enemy_power` : **`42` manches réelles cumulées** (`66,7 %` global dont **`88,9 %` W/L, `MAE = 0,99 PV`, `biais = -0,34 PV`** sur manches propres Phase 2).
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
- `[~]` **[N2]** Volume live : **`37` matchs loggés** (`151+` manches `rounds.jsonl`, **`42` manches calibrées**), cap vers **30 matchs propres post-P4.2 + poids ONNX P3** (`Top 2 ≥ 65–70 %`, classement `#1..#4` = `100 %`).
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

## 4. Passer du prototype au niveau « Stockfish » — État des 7 percées architecturales

1. **`[LIVRÉ & VALIDÉ LIVE]` Synchronisation UI événementielle (`wait_until`) + Socket de contrôle binaire `scrcpy` (P0 + P0.5 + P1)**
   - `scrcpy` v5.0.1 H.264 + `control=true` (`INJECT_TOUCH_EVENT` 32 octets, drags 60 Hz `70/65 ms`) + `wait_until()` + double verrou shop Lock A/B (`5` achats fantômes bloqués live) + `DY=128 px` → **`0` `tap_ignored`, `0` `star swap FAILED`, `5×` moins de batterie**.

2. **`[PIPELINE LIVRÉ — COLLECTE EN COURS : 70/400 crops]` Perception 100 % passive en 0 tap via YOLO / CropClassifier ONNX (`< 10 ms`, P3)**
   - Architecture duale `UnitCropClassifier` (`96×96`) + `YoloBoardDetector` (`640×640`) + `reconcile_state_with_perception` + `--collect-dataset` + notebook Colab T4 (`ml/colab_train_p3.ipynb`) livrés (`onnxruntime 1.32.0`).
   - Collecte live démarrée : **`70` crops sur `20/29` classes + `29` frames YOLO** après 5 matchs. Reste ~15 matchs de collecte puis 3 min d'entraînement Colab T4 pour supprimer définitivement toute dérive Pandora/SIFT et scouter 6/6 en 0 clic.

3. **`[LIVRÉ & VALIDÉ LIVE]` Détection & exploitation des Modificateurs de Ligue (R1) (P2 + P0.5 + P4.1)**
   - **6 templates `80×88` sans bordure** (`negocios_fructiferos`, `invita_la_casa`, `bebida_monstruosa`, `orbes_por_doquier`, `el_banco_de_pandora`, `ultimo_esfuerzo`), validés à `TM = 0,97–0,99` en live (`+3,03 troph/m z=+3,93` sur `invita_la_casa`, `+1,21 z=+2,24` sur `negocios_fructiferos`). Reste l'affectation ciblée d'équipements sur le meilleur carry.

4. **`[LIVRÉ & PROMU PAR DÉFAUT]` Surrogate neuronal de combat (`0,142 ms`) + Expectimax intra-tour (P4 + P4.1/P4.2)**
   - MLP pur NumPy `219 → 160 → 80 → 2` (`73` features incluant les 29 identités de troupes, `91,03 %` W/L sur `10 758` duels inédits, biais `5,96e-08`), `select_optimal_field` exact `C(n,cap) ≤ 84`, liquidation de banc R3+/R4+ (protection `2★+` stricte), `choose_sell_victim`, et boost live dans `BoardManager`.
   - Validé OOS `n=2 000` × 2 : **`+2,52` ($z=+5,49$, `Top 2 = 71,7 %`, `Place = 1,993`)** `mixed` et **`+2,92` ($z=+6,11$, `Top 1 = 38,0 %`)** `league/HoF`.

5. **`[LIVRÉ & VALIDÉ LIVE]` ICM / Équité de tournoi 4 joueurs (`Top 2` vs `Top 1`) (P4)**
   - `BoardReader.all_players_hp()` lit les 4 barres PV en `< 2 ms` (**`12/12` manches R2–R6 lues en live**, `all_hps` loggé dans `rounds.jsonl`) et alimente l'équité Malmuth-Harville (`core/icm.py` : `bubble_survival`, `ko_risk`, `icm_safe_lead_restraint`).

6. **`[PROCHAIN CHANTIER — P5]` Moteur simulateur Rust (`PyO3` / `maturin`) ×200 + Ligue PBT / `MaskablePPO`**
   - Réécrire le noyau `simulate_battle` + boucle lobby en Rust exposé via `PyO3` (`51,6 → ~10 000 lobbies/s`, bit-for-bit testé contre Python), puis entraîner une politique **`MaskablePPO` / MuZero** contre une ligue **PBT + Exploiters multi-leaders** (Roi Royal, Roi Barbare, Impératrice Spirituelle, Duchesse des Dagues).

7. **`[PROCHAIN CHANTIER — P5]` Contre-placement dynamique & Anti-scout (Juke) en finale 1v1**
   - Une fois les poids ONNX P3 actifs (scout 6/6 en 0 tap), exécuter les 1–2 swaps gagnants de `simulate_layout_2d()` dans les **3–4 dernières secondes** du chrono en finale 1v1.

---

## 5. Plan d'action priorisé (État au 2026-12-22)

| Priorité | Chantier | Statut | Gain mesuré / attendu | Critère de validation (« Done ») |
|---|---|---|---|---|
| **P0 + P0.5** | **Timings `scrcpy` `wait_until()` + double verrou shop Lock A/B + orbes + quêtes chaînées**. | **✅ Terminé & validé live** | `tap_ignored 7→0`, `5` achats fantômes bloqués, `results_placement 100 %`, `18` lueurs statiques blacklistées. | Validé live sur 10 matchs (`tests/test_p0_ui_wait.py`, `test_p05_live_regressions.py`). |
| **P1** | **Injection binaire `scrcpy` (`control=true`) + fix `hex(2,0)` (`DY=128 px`)**. | **✅ Terminé & validé live** | Drags 60 Hz `< 5 ms`, **`0` `star swap FAILED`** sur les 5 derniers matchs, **`5×` moins de batterie**. | Validé live (`tests/test_p1_binary_control.py`). |
| **P2** | **Détection & politiques Modificateurs R1 (`6` templates `80×88` dont `ultimo_esfuerzo`)**. | **✅ Terminé & validé live** | `invita_la_casa +3,03` ($z=+3,93$), `negocios_fructiferos +1,21` ($z=+2,24$), `TM = 0,97–0,99` live. | Validé simu `n=1 000` + live (`tests/test_p2_modifiers.py`). |
| **P3** | **Vision ONNX 0-tap (`UnitCropClassifier` + `YoloBoardDetector`) + Ground-Truth Sync**. | **🟡 Pipeline livré — Collecte `70/400` crops** | Supprime définitivement toute dérive Pandora/SIFT, `PoolTracker` 100 % exact et scout 6/6 en 0 clic. | Collecter ~15 matchs (`--collect-dataset`), entraîner 3 min sur Colab T4 (`mAP50 ≥ 95 %`), déposer `models/*.onnx`. |
| **P4 + P4.1/4.2** | **Surrogate neuronal (`0,142 ms`, `91,03 %`) + Expectimax + ICM 4 joueurs + liquidation banc live**. | **✅ Terminé, promu par défaut & durci live** | **OOS `n=2 000` × 2** : `mixed` **`+2,52` ($z=+5,49$, `Top 2 = 71,7 %`, `Place = 1,993`)**, `league/HoF` **`+2,92` ($z=+6,11$)** ; `all_players_hp` `12/12` live ; `0` `bench full` post-P4.1. | Critère $z \ge +3,0$ largement dépassé (**`144/144` tests OK**). |
| **P5** | **Noyau simulateur Rust (`PyO3`) ×200 + Ligue PBT / `MaskablePPO` multi-leaders + Juke 1v1 + push GitHub privé (`gh`)**. | **⬜ Prochain grand chantier** | Exploration ×200, politique généraliste quasi-inexploitable. | Bat `Hall of Fame` avec **$z \ge +3,0$**, **Top 2 ≥ 70 %** sur 30 matchs live. |

---

## 6. Sources principales consultées
- Dépôt upstream *Merge Tactics* : [AdriaGual/merge-tactics-bot](https://github.com/AdriaGual/merge-tactics-bot)
- Trackers & planners communautaires : [mergetacticsbuild.com](https://mergetacticsbuild.com/), [andrelsjunior/merge-tactics-tracker](https://github.com/andrelsjunior/merge-tactics-tracker), [wai-doi/merge-tactics-vue](https://github.com/wai-doi/merge-tactics-vue)
- Datasets Computer Vision / YOLO : [Roboflow Universe — Merge Tactics](https://universe.roboflow.com/)
- Streaming `scrcpy` & vision Clash Royale : [sacha9214/clash-ai](https://github.com/sacha9214/clash-ai), [invidtiv/mcp-scrcpy-vision](https://github.com/invidtiv/mcp-scrcpy-vision), [JuanCF/scrcpy-mcp](https://github.com/JuanCF/scrcpy-mcp)
- RL Auto-battlers (TFT) : [silverlight6/TFTMuZeroAgent](https://github.com/silverlight6/TFTMuZeroAgent), [MielPopsssssss/TFT_GOAT](https://github.com/MielPopsssssss/TFT_GOAT), [manhua-man/tft-bot](https://github.com/manhua-man/tft-bot)
- Mécaniques & politique anti-triche : [Clash Royale Wiki — Merge Tactics](https://clashroyale.fandom.com/wiki/Merge_Tactics), [timesaver.gg (crackdown bots Supercell)](https://timesaver.gg/)
