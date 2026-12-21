# Checklist & Benchmark — Conception des Bots *Merge Tactics* (Web vs État local vs SOTA)

> **Date de l'audit** : 2026-12-21  
> **Cible auditée** : `C:\Users\kojik\.gemini\antigravity\scratch\merge-tactics-bot` (Saison 12, Roi Royal)  
> **Méthode** : confrontation factuelle entre (1) les projets *Merge Tactics* publics recensés en ligne, (2) les meilleures architectures publiques d'auto-battlers / Clash Royale (TFT, CR AI, pipelines vision/input Android), et (3) le code réel du dépôt local (`README.md`, `REPRISE_PROJET.md`, `ROADMAP_STOCKFISH.md`, `core/`, `config/`, `sim/`).

---

## 0. Légende & Échelle d'évaluation

### Statuts de la checklist
- `[x]` — **Validé & présent** dans le code local (vérifié dans le dépôt).
- `[~]` — **Partiellement implémenté** (base fonctionnelle présente, mais couverture incomplète ou non validée en live).
- `[ ]` — **Absent** (à construire ou écart assumé).

### Niveaux de référence
- **N1 — Standard Web (*Merge Tactics* public)** : ce que propose l'existant open-source *Merge Tactics* ([`AdriaGual/merge-tactics-bot`](https://github.com/AdriaGual/merge-tactics-bot), datasets [Roboflow Universe](https://universe.roboflow.com/), trackers/planners comme [mergetacticsbuild.com](https://mergetacticsbuild.com/), [`merge-tactics-tracker`](https://github.com/andrelsjunior/merge-tactics-tracker), [`merge-tactics-vue`](https://github.com/wai-doi/merge-tactics-vue)).
- **N2 — Avancé (dépasse l'existant *Merge Tactics*)** : ingénierie de compétition propre à un fork sérieux (modélisation probabiliste exacte, simulateur headless, télémétrie, tests statistiques hors-échantillon).
- **N3 — SOTA / « Stockfish » (aligné sur les meilleurs bots TFT / CR / mobiles)** : [`sacha9214/clash-ai`](https://github.com/sacha9214/clash-ai), [`silverlight6/TFTMuZeroAgent`](https://github.com/silverlight6/TFTMuZeroAgent), [`MielPopsssssss/TFT_GOAT`](https://github.com/MielPopsssssss/TFT_GOAT), [`manhua-man/tft-bot`](https://github.com/manhua-man/tft-bot), streaming `scrcpy`, search/RL profond.

---

## 1. Cartographie de l'existant en ligne (Synthèse)

| Catégorie | Références publiques trouvées | Stack & Capacités clés | Limites constatées en ligne |
|---|---|---|---|
| **Bot *Merge Tactics* direct** | [`AdriaGual/merge-tactics-bot`](https://github.com/AdriaGual/merge-tactics-bot) | Python, OpenCV (template/SIFT), ADB, CLI headless, UI espagnole `900x1600`, plan fixe 6 troupes, *merge-first*, orbes, quêtes de leader. | Pas de tracker de pool partagé, pas de scouting ennemi, pas de simulateur, pas de solveur de placement, pas de télémétrie EV, dépendance langue ES + résolution fixe. |
| **Datasets CV *Merge Tactics*** | Roboflow Universe (`merge-tactics-board-v2`, `Merge Tactics Card Detection`, `merge-tactics-shop`, `Merge Tactics AI`) | Bounding boxes annotées exportables YOLOv8/v9/v11 pour cartes du shop et unités sur le plateau. | Souvent figés sur d'anciennes saisons ; qualité variable selon les skins et effets visuels. |
| **Compagnons / Trackers** | [mergetacticsbuild.com](https://mergetacticsbuild.com/), [`andrelsjunior/merge-tactics-tracker`](https://github.com/andrelsjunior/merge-tactics-tracker), [`wai-doi/merge-tactics-vue`](https://github.com/wai-doi/merge-tactics-vue) | Tier lists dynamiques, synergies, leaderboards Top 10k, suivi de placements via deltas de trophées sur l'API officielle Clash Royale. | Outils d'analyse passive (aucune boucle de jeu autonome). |
| **Bots Clash Royale SOTA** | [`sacha9214/clash-ai`](https://github.com/sacha9214/clash-ai), [`mcp-scrcpy-vision`](https://github.com/invidtiv/mcp-scrcpy-vision), [`scrcpy-mcp`](https://github.com/JuanCF/scrcpy-mcp) | Serveur `scrcpy` (flux H.264 30–60 FPS, latence ~30–50 ms), socket binaire d'injection d'inputs, YOLO temps réel + OpenCV ROIs. | Complexité d'intégration supérieure à `adb screencap` (`av`/`ffmpeg`). |
| **Bots Auto-battler RL SOTA (TFT)** | [`silverlight6/TFTMuZeroAgent`](https://github.com/silverlight6/TFTMuZeroAgent), [`MielPopsssssss/TFT_GOAT`](https://github.com/MielPopsssssss/TFT_GOAT), [`manhua-man/tft-bot`](https://github.com/manhua-man/tft-bot) | Moteur headless rapide (Rust/C++/Python), `PettingZoo`, `MaskablePPO` (action masking), `MuZero` (*self-play* + *frame stacking*), surrogate neuronal de combat. | Coût de fidélité simulateur élevé ; sensibilité extrême aux artefacts du simulateur (*reward hacking*). |
| **Contexte anti-triche / ToS** | Politique *Safe and Fair Play* Supercell & vagues de bans rapportées ([timesaver.gg](https://timesaver.gg/)) | Supercell sanctionne activement les bots tiers, scripts ADB et exploits de lobbies bots (bans définitifs et rollbacks leaderboard). | **Risque critique** sur tout compte principal si l'automatisation viole les CGU. |

---

## 2. Scorecard globale — Où se situe ton bot aujourd'hui ?

| Domaine | N1 (Standard Web *Merge Tactics*) | N2 (Avancé) | N3 (SOTA Auto-battler) | Verdict honnête |
|---|:---:|:---:|:---:|---|
| 1. Architecture & Ingénierie | 100 % | 100 % | ~55 % | Très propre et modulaire (`config/core/sim/tests/utils`). |
| 2. Transport Android (Capture & Input) | 100 % | ~80 % | 0 % | `gzip-1` + fusion `tap_and_screenshot` excellents pour ADB, mais aucun `scrcpy`. |
| 3. Vision par ordinateur (Perception) | 100 % | ~75 % | ~20 % | SIFT parallèle + étoiles + orbes + portraits solides ; zéro YOLO/OCR, langue ES & `900x1600`. |
| 4. Modélisation des règles & Pool | 100 % | ~90 % | ~50 % | `PoolTracker` hypergéométrique exact ; manque modificateurs et multi-leaders. |
| 5. Stratégie, Économie & Recherche | 100 % | ~80 % | ~20 % | `TurnSearchPlanner` v2 validé OOS ; pas encore de vrai Beam/Expectimax profond ni RL. |
| 6. Scouting & Placement tactique | 100 % | ~85 % | ~25 % | Scouting R4+ SIFT + `PlacementSolver` `4×5` ; pas encore de micro-sim 2D des placements. |
| 7. Simulateur & Calibration statistique | 100 % | ~90 % | ~35 % | `tournament_lab.py` + `z-score` apparié ; simulateur encore Python (non Rust/C++), vérités terrain à finir. |
| 8. Optimisation / IA / Self-Play | 100 % | ~75 % | ~20 % | `(1+λ)` évolutif + Hall of Fame ; pas encore CMA-ES, PPO ou MuZero. |
| 9. Télémétrie, Autopsie & Monitoring | 100 % | ~95 % | ~40 % | `rounds.jsonl` + `stats_report.py` + `autopsy_rounds.py` ; pas de UI web ni d'API officielle CR. |
| 10. Résilience, Multi-device & Scalabilité | ~70 % | ~40 % | 0 % | `run_tablet.py` sûr (`wm size reset`), mais pas d'auto-reconnect ADB ni multi-instances. |
| 11. Humanisation / Anti-détection (audit) | — | 0 % | 0 % | **Totalement absent** (inputs linéaires/déterministes). Voir avertissement § 3.11. |

> **Constat central** : sur le **cerveau stratégique, la rigueur statistique et la télémétrie**, ton bot dépasse déjà très largement tout ce qui est public en ligne sur *Merge Tactics*. Ses vraies faiblesses par rapport à l'état de l'art général sont : (1) la couche **transport/vision** (`adb screencap` au lieu de `scrcpy`, pas de YOLO/OCR, ES/`900x1600`), (2) la **vérité terrain live** (seulement 6 matchs enregistrés avant le dernier lot de correctifs, ADB absent sur ce PC), (3) la **profondeur algorithmique** (pas encore Expectimax/Beam multi-étapes ni micro-sim 2D de combat pour le placement), et (4) la **couverture méta** (un seul leader optimisé, modificateurs de ligue absents).

---

## 3. Checklist ultra-détaillée par pilier

### 3.1 Architecture & Qualité logicielle
- `[x]` **[N1]** Boucle principale *Sense-Think-Act* découplée (`bot.py`, `core/game_logic.py`, `core/board_state.py`, `core/strategy.py`, `core/adb_controller.py`).
- `[x]` **[N1]** Exécution headless en CLI (`python bot.py`, `--no-search`, `--duration`, `--matches`, `--ruler`, `--planner`).
- `[x]` **[N1]** Séparation stricte des données de configuration (`config/unit_costs.py`, `traits.py`, `season_tier.json`, `rulers.py`, `quest_rewards.py`).
- `[x]` **[N2]** Suite de tests unitaires automatisés couvrant logique, vision/rapports, pool, recherche, placement, self-play et autopsie (**50/50 tests OK**).
- `[x]` **[N2]** Documentation opérationnelle et gouvernance d'itération (`README.md`, `REPRISE_PROJET.md`, `ROADMAP_STOCKFISH.md`, `sim/README.md`).
- `[x]` **[N2]** Bascule A/B live intégrée (`--planner {greedy,search}` tracé dans `logs/rounds.jsonl`).
- `[ ]` **[N3]** Découplage complet en worker asynchrone (calcul de décision + perception en parallèle des animations ADB de `280–460 ms` — **P4**).
- `[ ]` **[N3]** Interface de contrôle/monitoring web ou tray légère (start/stop, état temps réel, courbes EV, alertes templates inconnus).

---

### 3.2 Transport Android — Capture & Injection d'inputs
- `[x]` **[N1]** Connexion ADB automatique multi-endpoints BlueStacks (`127.0.0.1:5555`, `:5556`, `:5565`) + override `ADB_SERIAL` / `ADB_ENDPOINTS` / `ADB_AUTO_CONNECT`.
- `[x]` **[N1]** Fallback de capture `screencap -p` (PNG) opérationnel.
- `[x]` **[N2]** Capture accélérée `exec-out "screencap | gzip -1"` + `zlib.decompress` (~2,2× plus rapide que raw RGBA, ~0,30 s en `900x1600`).
- `[x]` **[N2]** Commandes fusionnées `tap_and_screenshot()` et `swipe_and_screenshot()` (1 seul spawn `adb.exe` + shell Android par action, gain ~200–300 ms/achat).
- `[x]` **[N2]** Batch d'actions `tap_many()` pour ramasser plusieurs orbes en 1 appel ADB.
- `[x]` **[N2]** Gestion propre d'une tablette physique (`run_tablet.py` passe `1600x2560 → 900x1600` et restaure `wm size reset` via `atexit`/`finally`/`Ctrl+C`).
- `[~]` **[N2]** ADB fonctionnel sur le poste courant (noté **absent du `PATH`** sur ce PC dans l'audit P0 — à installer pour tests live).
- `[ ]` **[N3]** Pipeline **`scrcpy` serveur H.264** (`av`/`ffmpeg`) pour un flux 30–60 FPS à ~30–50 ms de latence au lieu de ~300 ms (`adb screencap`).
- `[ ]` **[N3]** Injection d'événements via le **socket de contrôle binaire `scrcpy`** (ou écriture bas niveau `/dev/input/event*`) pour supprimer complètement la latence `adb shell input`.

---

### 3.3 Vision par ordinateur & Perception de l'état de jeu
- `[x]` **[N1]** Détection des phases de jeu (déploiement, bataille, fin de partie, écran de récompenses).
- `[x]` **[N1]** Lecture du shop (3 cartes + coût + détection de la flèche verte de fusion `is_merge`).
- `[x]` **[N1]** Lecture du badge d'élixir doré et collecte des orbes sur l'arène (vert, cyan, magenta, or) avec filtrage HSV anti-herbe.
- `[x]` **[N1]** Lecture des templates de boutons (`Batalla`, `Vender`, `Jugar de nuevo`, `Abandonar`).
- `[x]` **[N2]** Identification SIFT optimisée (`nfeatures=180`, pré-tri HSV `0,1 ms`, limité aux 29 troupes actives Saison 12) + parallélisation `ThreadPoolExecutor(3)` (**48–64 ms** vs 255 ms).
- `[x]` **[N2]** Lecture fine des **étoiles (`1★..3★`) alliées ET ennemies** avec ROI à gauche de la barre de vie (anti-confusion armures grises type PEKKA `1★`).
- `[x]` **[N2]** Lecture continue du **chrono de déploiement** (`deploy_time_ratio`, `0,2 ms`, invariant à la durée du round 20 s / 40 s).
- `[x]` **[N2]** Détection des **PV exacts (`1..10`)**, des **cases vides** du banc et des hexagones (`is_hex_empty`), et du **classement final `#1..#4`** (`results_placement`).
- `[x]` **[N2]** Détection indépendante des chiffres pour l'icône de quête dorée (`quest_icon`) et reconnaissance template + SIFT des offres de récompenses (`templates/rewards/`).
- `[x]` **[N2]** Repérage du **prochain adversaire** (`top_bar_matchup`, halo cyan vs rose) et identification de portrait de leader (`dagger_duchess.png`).
- `[x]` **[N2]** Outils de capture/diagnostic vision (`utils/diagnose.py`, `utils/card_sync.py`, sauvegarde auto des icônes inconnues `debug_images/rewards/`).
- `[~]` **[N2]** Bibliothèque de portraits de leaders (`templates/rulers/`) : seule **`dagger_duchess.png`** est calibrée (manquent Roi Barbare, Impératrice Spirituelle, Reine Gobeline, Elixir Loong, Duchesse classique, etc.).
- `[~]` **[N2]** Bibliothèque de récompenses (`templates/rewards/`) : 16 fichiers présents, mais de nouvelles icônes `unknown_*.png` peuvent encore apparaître en live.
- `[ ]` **[N2]** Support **multi-langues** (au moins anglais + français en plus de l'espagnol).
- `[ ]` **[N2]** Coordonnées **relatives / normalisées** (indépendantes du ratio et de la résolution fixe `900x1600`).
- `[ ]` **[N3]** Détection **YOLO (YOLOv8/v11)** fine-tunée (ex. datasets Roboflow *Merge Tactics* + captures live Saison 12) pour identifier simultanément **toutes** les unités alliées et ennemies sur le plateau malgré animations, VFX et superpositions.
- `[ ]` **[N3]** **OCR moderne** (ex. PaddleOCR / EasyOCR / modèle léger ONNX) pour lire dynamiquement les modificateurs de ligue, noms de troupes, coûts et compteurs de PV sans templates rigides.
- `[ ]` **[N3]** Détection live du **modificateur de ligue** en Round 1 et de l'**inventaire d'équipements** (et sur quelles unités ils sont équipés).

---

### 3.4 Modélisation des règles, Économie & Pool partagé
- `[x]` **[N1]** Tables saisonnières alignées (29 troupes actives, coûts en élixir, 2 traits par troupe, seuils `2/4/6`, exclusion des troupes uniquement débloquables par quête).
- `[x]` **[N1]** Mise à jour semi-automatisée de la tier list (`utils/fetch_tier_list.py` → `config/season_tier.json`).
- `[x]` **[N2]** **`PoolTracker` exact** (`core/pool_tracker.py`) avec comptes réels par coût `{2: 8, 3: 6, 4: 4, 5: 4}`, exclusion du shop visible et des troupes verrouillées (`LOCKED_TROOPS`).
- `[x]` **[N2]** Probabilités **hypergéométriques exactes** de tirage sans remise (`draw_prob`, `hit_prob_in_refreshes`, `expected_shop_merge_prob`, `next_star_odds`).
- `[x]` **[N2]** Modélisation du **cycle économique Gobelin à lances** (`spear_goblin` : `2★` vendu `5 + 1` fusion = `+2` profit pur) et de la mécanique `merge_sell`.
- `[~]` **[N2]** **Vérification des règles patchées contre le jeu réel** : plusieurs hypothèses de `sim/tournament_lab.py` restent à confirmer via `logs/rounds.jsonl` (règle `is_summon` / `is_dummy` pour **Undead**, multiplicateurs d'étoiles exacts, stats `1★` réelles, effets exacts d'équipements).
- `[ ]` **[N2]** **Détection & prise en compte des modificateurs de ligue** (actuellement retirés du lab et non lus en live) : *Chaos Chaos*, *Coaching*, *Pandora's Bench*, modificateurs de leader, etc.
- `[ ]` **[N2]** **Suivi multi-adversaires complet du pool** : aujourd'hui, `PoolTracker` reçoit uniquement le snapshot partiel (max `4` unités) du *prochain* adversaire en R4+ ; un tracker SOTA maintient une croyance (*belief state*) sur les **3 adversaires** et libère les copies dès qu'un joueur est éliminé.
- `[ ]` **[N3]** Détection/mise à jour automatique des **équilibrages (patchs)** via scraping structuré + alertes de dérive si le winrate simulé diverge du winrate live.

---

### 3.5 Stratégie, Décision & Recherche intra-tour
- `[x]` **[N1]** Stratégie *merge-first* et respect d'une composition cible cohérente issue de la tier list saisonnière.
- `[x]` **[N1]** Gestion multi-phases (déploiement / bataille / récompenses / fin de match) et collecte de quêtes de leader.
- `[x]` **[N2]** Courbe **Roi Royal** dédiée (perte contrôlée R1, pivot permanent R2, exception anti-**Duchesse des Dagues** détectée en R1).
- `[x]` **[N2]** **Priorité absolue `3★` immédiate** (`copies == 3`) avec autorisation de vendre n'importe quelle `1★` du banc pour la financer.
- `[x]` **[N2]** Protection anti-piège (`dead_copy_gate` bloquant une 3e copie morte lorsque le pool ne peut plus finir `3★`, et interdiction Tier D `royal_ghost`).
- `[x]` **[N2]** **`TurnSearchPlanner` v2** (`core/turn_search.py`), sous-classe monotone de `DeployPlanner` validée hors-échantillon (`2 000` seeds × 2 modes : `mixed +0,35 troph/m`, `legacy +0,40 troph/m`, 4/4 tranches positives).
- `[x]` **[N2]** **Vente éclair (`fast-swipe`)** et gestion stricte du budget chrono (coupure des cycles payants à `< 18 %`, réserve `13 %` pour `BoardManager`, urgence `3★` jusqu'à `3 %`).
- `[x]` **[N2]** Ordre optimal des **Quêtes de Leader** validé par tournoi causal apparié (`steady_income` remonté `#5 → #2` en T1, `team_size` `#1` en T3).
- `[~]` **[N2]** **Denial / Hate-drafting** : implémenté dans `TurnSearchPlanner` mais désactivé par défaut car négatif à 4 joueurs (`-0,22 troph/m`, `z = -1,31`) ; **reste à valider spécifiquement en finale 1v1** (`denial_only_1v1=True`).
- `[~]` **[N2]** **Multi-Rulers** : seul `royale_king` a un profil finement optimisé (+ profil générique `standard`). Manquent profils dédiés pour *Spirit Empress*, *Goblin Queen*, *Elixir Loong*, *Barbarian King*, *Battle Machine*, *Dagger Duchess*.
- `[ ]` **[N2]** **Pivots dynamiques souples** : sortir d'un plan figé dès qu'une synergie est fortement contestée dans le pool (au lieu de s'accrocher au plan initial).
- `[ ]` **[N3]** **Vrai solveur intra-tour (Beam Search / Expectimax, `< 50 ms`)** évaluant des séquences complètes `(acheter, vendre, roller, garder élixir)` avec une fonction de valeur rigoureuse :

$$V(\text{état}) = w_{\text{combat}} \cdot \mathbb{E}[\text{duel}] + w_{\text{econ}} \cdot E_{\text{net}} + w_{\text{out}} \cdot \mathbb{E}[\text{fusion / synergie}] - w_{\text{risk}} \cdot \mathbb{P}(\text{KO})$$

- `[ ]` **[N3]** **Quêtes contextuelles** $Q(r \mid \text{manche}, \text{PV}, \text{copies}, \text{synergies})$ au lieu d'une table de priorité quasi-statique + **affectation optimale des équipements** par unité.
- `[ ]` **[N3]** **Politique apprise (RL)** : `MaskablePPO` (masquage dynamique des actions illégales, cf. `TFT_GOAT` / `manhua-man/tft-bot`) ou **Stochastic MuZero** avec *frame stacking* (cf. `TFTMuZeroAgent`).

---

### 3.6 Scouting & Placement tactique
- `[x]` **[N1]** Placement de base par rôle (tanks devant, distance derrière).
- `[x]` **[N2]** **Scouting live R4+** (`BoardManager.scout_next_opponent`) : clic portrait rose, mesure `heavy_side` / `backline_side` / `enemy_power` + signal `scout_threat_high` déclenchant l'All-In, puis retour immédiat sur notre plateau.
- `[x]` **[N2]** **Scouting des noms ennemis via SIFT** (jusqu'à `4` unités triées par étoiles décroissantes, budget `2,2 s`) alimentant à la fois `PlacementSolver` et `PoolTracker.update_opponent()`.
- `[x]` **[N2]** **Solveur géométrique `4×5`** (`core/placement_solver.py`, `< 10 ms`) : miroir `heavy_side`, *corner-dodge* des carries, bonus distance *Blaster*, alignement *Assassin* sur `backline_side`, pénalités anti-AoE et anti-perforation, swaps minimaux (`≤ 2` drags).
- `[x]` **[N2]** **Triple verrou anti-écrasement `2★/3★`** + retry visuel auto (`460 ms → 560 ms`) sur les drags plateau.
- `[~]` **[N2]** **Couverture du scouting** : limité à `4` unités du *prochain* adversaire (en R4+ et si chrono `≥ 50 %`). Les 2 autres adversaires vivants et les rounds 1–3 ne sont pas scannés pour le pool.
- `[ ]` **[N3]** **Placement par micro-simulation 2D** : évaluer 15–30 placements candidats directement dans un moteur de combat rapide (`~25–50 ms`) pour maximiser le winrate exact puis les PV préservés (au lieu d'une heuristique géométrique pure).
- `[ ]` **[N3]** **Anti-scout / Juke en finale 1v1** : ne placer ou déplacer le carry / les assassins que dans les dernières secondes du chrono pour empêcher un adversaire humain (ou bot) de contre-placer.

---

### 3.7 Simulateur & Validation statistique
- `[x]` **[N2]** **Simulateur unifié** `sim/tournament_lab.py` (29 troupes, 12 traits patchés 8 déc., équipements, quêtes T1/T2/T3, mode `mixed` 3 archétypes parmi 6 + `legacy`).
- `[x]` **[N2]** **Élimination des biais de simulation** : flux RNG séparés (`_seed_for` pour `shop`, `pairing`, `starter`, `quests`), tirage d'initiative équitable, tie-break aléatoire (fin du biais `Side A`).
- `[x]` **[N2]** **Discipline statistique stricte** : comparaison appariée par seeds, calcul d'erreur standard et `z-score`, validation hors-échantillon (`n = 1 000..2 000`), porte de promotion **`|z| ≥ 2,5`** (t'a déjà sauvé d'un faux signal sur `CHAMPION_WEIGHTS` à `n = 500`).
- `[x]` **[N2]** **Ablations isolées** avant merge (`spike_only`, `dead_gate_only`, `cycle_gate_only`, `denial_only`).
- `[~]` **[N2]** **Fidélité Sim-to-Real** : l'écart entre le simulateur et les vraies parties (statistiques `1★`, DPS effectif des capacités, pathfinding, *Frenzy Time*, `is_summon`/`is_dummy` Undead) n'est **pas encore calibré automatiquement** à partir de `logs/rounds.jsonl`.
- `[ ]` **[N3]** **Cœur de simulation compilé (Rust / C++ / Numba)** : passer de ~85 lobbies/s (Python pur) à **5 000–50 000 lobbies/s** (cf. `manhua-man/tft-bot`) pour débloquer le RL à grande échelle et le Beam Search avec rollouts.
- `[ ]` **[N3]** **Modèle *surrogate* neuronal de combat** (cf. `TFT_GOAT`) entraîné sur les vrais résultats de duels (`logs/rounds.jsonl` + sim haute fidélité) pour prédire instantanément $\mathbb{P}(\text{win})$ et la perte de PV attendue en `< 1 ms`.

---

### 3.8 Optimisation automatique & Self-Play
- `[x]` **[N2]** Infrastructure **`sim/self_play.py`** + **`sim/hall_of_fame.json`** (`gen0_p1_champion`) multi-cœurs (`ProcessPoolExecutor`, safe Windows).
- `[x]` **[N2]** Espace génétique de **23 gènes** couvrant `StrategyWeights` (16), `TurnSearchConfig` (1) et `PowerWeights` (6 — incluant la sélection du plateau).
- `[x]` **[N2]** Porte de promotion anti-surapprentissage (`z ≥ +2,5` en holdout + non-régression contre le Hall of Fame) et log de diff exact par gène (`format_genome_diff`).
- `[~]` **[N2]** 1re campagne exécutée (`gen=6, pop=6`, holdout `+0,86 ± 0,85`, `z = +1,02`, non promu comme attendu). **Besoin de campagnes plus longues** une fois le simulateur calibré sur le live (et surtout après éventuelle accélération Rust/Numba).
- `[ ]` **[N3]** Optimiseur de covariance adaptative (**CMA-ES** / OpenAI-ES) remplaçant la mutation gaussienne `(1+λ)` pour capturer les corrélations entre gènes (ex. `w_threshold` ↔ `w_carry_link` ↔ `mid_game_reserve`).
- `[ ]` **[N3]** **Ligue co-évolutive (Population-Based Training / exploiters)** entraînant des adversaires adaptatifs (ex. Roi Barbare, Impératrice Spirituelle, Duchesse des Dagues) afin d'éviter un optimum fragile contre une méta fixe.

---

### 3.9 Télémétrie, Autopsie & Observabilité
- `[x]` **[N1]** Logging runtime local détaillé pour le debug.
- `[x]` **[N2]** **Tableau de bord CLI** (`utils/stats_report.py` / `voir_stats.bat`) : KPIs, tendances, top synergies/troupes/quêtes, filtres (`--last`, `--ruler`, `--since`), export `--csv`, mode `--demo`.
- `[x]` **[N2]** **Télémétrie structurée par manche** (`logs/rounds.jsonl`, `schema_version: 1`) : `match_id`, `planner`, `hp_start/end/delta`, `result`, `final_place`, `buys`, `sells`, `decision_trace`, `board_actions`, `copies`, `active_synergies`, `rewards_taken`, `scout_intel`.
- `[x]` **[N2]** **CLI d'autopsie EV post-match** (`utils/autopsy_rounds.py`) : détecte pertes `≤ -4 PV`, `spear_merge`/`3★` manquées et achats de 3e copie morte.
- `[~]` **[N2]** **Volume de données live insuffisant** : seulement **6 matchs** documentés avant les 4 derniers correctifs ; cible P4 = **30 matchs consécutifs** (`Top 2 ≥ 65–70 %`, détection classement `#1..#4` = `100 %`).
- `[ ]` **[N2]** **Synchronisation avec l'API officielle Clash Royale** (façon [`merge-tactics-tracker`](https://github.com/andrelsjunior/merge-tactics-tracker)) pour recouper les placements détectés par vision avec les deltas de trophées réels (vérité terrain 100 % fiable).
- `[ ]` **[N3]** **Autopsie EV différentielle automatique** : rejouer chaque `decision_trace` live dans le solveur offline (P1/P2) pour lister automatiquement le **Top 3 des erreurs les plus coûteuses en EV** et les erreurs de vision après chaque partie.

---

### 3.10 Résilience, Exploitation & Déploiement
- `[x]` **[N1]** Enchaînement autonome de parties (`Batalla → combat → Jugar de nuevo`).
- `[x]` **[N2]** Garde-fous sur les crashes/interruptions (`run_tablet.py` restaure la résolution tablette même sur `Ctrl+C`, lanceur de secours `reinitialiser_tablette.bat`).
- `[ ]` **[N2]** **Reprise automatique sur incident** : reconnexion ADB si câble instable, détection écran figé / pop-up serveur / maintenance / déconnexion Wi-Fi / mise à jour Clash Royale et relance propre de l'application.
- `[ ]` **[N2]** **Détection de session infinie / boucle bloquée** (*watchdog* : alerte ou stop si aucun changement de manche après $N$ minutes).
- `[ ]` **[N2]** **Support multi-appareils / multi-instances** pilotés en parallèle par un orchestrateur (ex. benchmarking live A/B `greedy` vs `search` sur deux instances).
- `[ ]` **[N3]** **CI/CD locale ou GitHub Actions** exécutant automatiquement la suite `tests/` + une régression rapide sur `tournament_lab.py` à chaque commit stratégique.

---

### 3.11 Humanisation, Sécurité & Conformité ToS *(Audit factuel)*
> [!WARNING]
> Automatiser Clash Royale viole les **Conditions d'Utilisation / Safe and Fair Play Policy** de Supercell (risque de ban permanent, y compris par détection comportementale sur ADB/émulateur). Ce bloc ne constitue pas une incitation à contourner un anti-triche : il documente objectivement **l'écart technique entre ton bot et la littérature publique** sur l'automatisation mobile.

- `[ ]` **[Audit]** Aucun bruit spatial gaussien sur les coordonnées de clic/drag (`adb shell input tap/swipe` utilise des coordonnées exactes déterministes).
- `[ ]` **[Audit]** Aucune trajectoire courbe (Bézier) ni profil de vitesse non linéaire (loi de Fitts / *ease-in-out*) sur les drags (`input swipe` est parfaitement linéaire à vitesse constante).
- `[ ]` **[Audit]** Aucune entropie temporelle sur les durées de maintien (*dwell time*) ni sur les pauses inter-actions / inter-matchs.
- `[ ]` **[Audit]** Aucune limite de fatigue / planification de sessions (un bot lancé en continu sans pause a une signature temporelle triviale).
- `[x]` **[Bonne pratique]** Utilisation d'un compte de test isolé recommandée et rappelée dans `README.md`.

---

## 4. Plan d'action priorisé (meilleur ROI pour passer de N2 à N3)

| Priorité | Chantier | Effort | Gain attendu | Critère de validation (« Done ») |
|---|---|---|---|---|
| **1 — Critique** | **Installer ADB + valider les 30 matchs live** avec `TurnSearchPlanner` et `PlacementSolver` actifs + compléter `templates/rulers/` et `unknown_*.png`. | Faible | **Validation Sim-to-Real** (élimine le risque d'optimiser dans le vide). | `30` matchs dans `logs/rounds.jsonl`, classement `#1..#4` = `100 %`, `Top 2 ≥ 65–70 %`. |
| **2 — Très élevé** | **Calibrer `tournament_lab.py` sur `logs/rounds.jsonl`** (stats `1★`, Undead/summons, équipements, modificateurs) + recouper via API CR. | Moyen | **Fiabilité des décisions** (supprime les biais du simulateur). | Écart `winrate`/dégâts simulé vs réel documenté et réduit. |
| **3 — Très élevé** | **Tester le `denial_only_1v1=True` + Solveur intra-tour Beam/Expectimax** (séquences `(buy, sell, roll, hold)` `< 50 ms`). | Élevé | **Vrai saut « Stockfish »** en EV. | `z ≥ +3,0` vs `TurnSearchPlanner` v2 sur `1 000+` seeds inédites. |
| **4 — Élevé** | **Placement par micro-simulation 2D** (15–30 placements testés dans le moteur de combat) + **YOLO** léger pour scout complet (toutes unités ennemies, sans limite à 4). | Élevé | **+Winrate direct en mid/late game** et fin du plafond SIFT. | Gain mesuré sur `tournament_lab.py` + `≥ 95 %` de détection plateau en live. |
| **5 — Élevé** | **Cœur simulateur rapide (Rust/Numba) + CMA-ES / `MaskablePPO`** + co-évolution multi-leaders. | Très élevé | **Puissance d'exploration ×100**. | Dépasse le Hall of Fame avec `z ≥ +2,5` sur `2 000+` lobbies holdout. |
| **6 — Moyen** | **Migration `scrcpy` (H.264 + control socket)** + exécution parallèle calcul/animation (**P4**). | Moyen | Latence divisée par **~6×** (moins de timeouts en fins de round serrées). | `< 50 ms`/frame, `0` timeout sur 30 matchs consécutifs. |
| **7 — Moyen** | **Watchdog / auto-reconnect ADB + détection modificateurs de ligue (OCR)**. | Moyen | Robustesse sur longues sessions + adaptation méta complète. | Reprise propre sur déconnexion simulée + modificateur logué en R1. |

---

## 5. Sources principales consultées
- Dépôt upstream *Merge Tactics* : [AdriaGual/merge-tactics-bot](https://github.com/AdriaGual/merge-tactics-bot)
- Trackers & planners communautaires : [mergetacticsbuild.com](https://mergetacticsbuild.com/), [andrelsjunior/merge-tactics-tracker](https://github.com/andrelsjunior/merge-tactics-tracker), [wai-doi/merge-tactics-vue](https://github.com/wai-doi/merge-tactics-vue)
- Datasets Computer Vision / YOLO : [Roboflow Universe — Merge Tactics](https://universe.roboflow.com/)
- Streaming `scrcpy` & vision Clash Royale : [sacha9214/clash-ai](https://github.com/sacha9214/clash-ai), [invidtiv/mcp-scrcpy-vision](https://github.com/invidtiv/mcp-scrcpy-vision), [JuanCF/scrcpy-mcp](https://github.com/JuanCF/scrcpy-mcp)
- RL Auto-battlers (TFT) : [silverlight6/TFTMuZeroAgent](https://github.com/silverlight6/TFTMuZeroAgent), [MielPopsssssss/TFT_GOAT](https://github.com/MielPopsssssss/TFT_GOAT), [manhua-man/tft-bot](https://github.com/manhua-man/tft-bot)
- Mécaniques & politique anti-triche : [Clash Royale Wiki — Merge Tactics](https://clashroyale.fandom.com/wiki/Merge_Tactics), [timesaver.gg (crackdown bots Supercell)](https://timesaver.gg/)
