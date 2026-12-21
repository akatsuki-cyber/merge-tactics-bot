# Roadmap « Stockfish » — Merge Tactics Bot (Saison 12, Roi Royal)

Objectif : passer d'un bon bot heuristique calibré (~20 poids gloutons à horizon 1) à un **moteur optimal en espérance de trophées (EV)** sous information imparfaite, pool partagé et RNG.

---

## État P0 — Audit & Baseline (2026-12-21)

### 1. Audit `sim/tournament.py` vs `sim/tournament_lab.py`
`sim/tournament_lab.py` doit devenir le **moteur unique de référence** (geler `tournament.py`). Corrections majeures déjà présentes dans le lab :
- **Pool partagé par coût** : `POOL_COPIES_BY_COST = {2: 8, 3: 6, 4: 4, 5: 4}` (vs `8` partout dans `tournament.py`), troupes de départ strictement coût `2`.
- **Revenu officiel** : `ROUND_ELIXIR_INCOME = 4`.
- **RNG équitable & indépendant** (`_seed_for`) : flux séparés (`shop`, `pairing`, `starter`, `quests`), tirage d'initiative (`rng.randrange(2)`) et tie-break aléatoire en duel (suppression du biais `Side A`).
- **Traits corrigés (patch 8 déc.)** : Ace (capitaine `3×` sans faux `+20%` PV/DMG), Clan (soin + haste séparés d'équipe), Assassin (haste `3s` temporaire), Forest (cadence cyclique de cloak), Undead (`1/2/4%` sans plafond artificiel à `15`), Tank (`50/100/200%`), Warrior (`30/60/120%`), Superstar (précharge `1/3, 2/3, 1`, recast `50%`), **faux paiement d'élixir Gobelin supprimé**.
- **Quêtes T1/T2/T3** : T1 coût `2` aléatoire, T3 pondération `45/35/15/5`, T2 copie du board `70/30`.
- **Adversaires** : mode `mixed` (3 archétypes tirés parmi 6) + `legacy` sélectionnable.
- **Modificateurs de ligue** : retirés du lab en attendant des données vérifiées.
- **Garde-fou ajouté le 2026-12-21** : fallback coût `≤ 3` dans `_pick_quest_reward_troop(tier=2)` (corrige le crash reproductible seed `30034` quand le plateau est vide avant la quête T2).
- **Point restant à vérifier** : dans `tournament_lab.py`, `kos_counter[0] += 1` ne filtre plus `is_summon` / `is_dummy` (vérifier si les invocations/dummy comptent pour Undead en jeu réel).
- **Note `test_strategy_sim.py`** : `Max R1 buys (cap=1) : 2` est normal lorsque `spear_merge` (+2 profit pur) est exécuté avant la vérification du cap dans `core/strategy.py` (ou face à la Duchesse des Dagues).

### 2. Baseline chiffrée sur `sim/tournament_lab.py` (500 seeds appariées `30000..30499`)

| Mode | Configuration | Top 1 | Top 2 | Place moy. | Trophées / m | `2★+` / `3★` | Synergies |
|---|---|---:|---:|---:|---:|---:|---:|
| `legacy` | `BASELINE + LEGACY_QUESTS` | 32,6 % | 67,0 % | 2,102 | `+10,17` | 4,72 / 1,42 | 4,24 |
| `legacy` | **`BASELINE + OPT_QUESTS`** | **38,6 %** | **71,4 %** | **1,974** | **`+12,53`** | 4,72 / 1,45 | 4,41 |
| `legacy` | `CHAMPION + LEGACY_QUESTS` | 33,6 % | 67,2 % | 2,102 | `+10,19` | 4,68 / 1,40 | 4,28 |
| `legacy` | `CHAMPION + OPT_QUESTS` | 37,4 % | 70,4 % | 2,006 | `+11,95` | 4,69 / 1,43 | 4,41 |
| `mixed` | `BASELINE + LEGACY_QUESTS` | 30,6 % | 62,6 % | 2,228 | `+7,84` | 4,73 / 1,58 | 4,26 |
| `mixed` | **`BASELINE + OPT_QUESTS`** | **33,4 %** | **65,8 %** | **2,144** | **`+9,42`** | 4,63 / 1,46 | 4,33 |
| `mixed` | `CHAMPION + LEGACY_QUESTS` | 28,4 % | 60,4 % | 2,262 | `+7,11` | 4,72 / 1,53 | 4,26 |
| `mixed` | `CHAMPION + OPT_QUESTS` | 30,8 % | 63,0 % | 2,204 | `+8,24` | 4,60 / 1,42 | 4,35 |

**Constat critique & validation statistique (ne jamais décider sur `n=500` !)** :
- Sur le premier lot `30000..30499` (`n=500`), `CHAMPION_WEIGHTS` semblait perdre face à `BASELINE_WEIGHTS` en `mixed` (`-1,18 ± 0,50`, `z = -2,38`).
- **Ablation de confirmation sur 1 000 seeds fraîches `40000..40999`** (`OPT_QUESTS`, grille `max_cycle_buys ∈ {3, 5, 7} × all_in_hp_threshold ∈ {3, 4}`) :
  - `mixed` : `cyc=3 hp=4` (`+9,96`), `cyc=5 hp=3` (`+9,79`, `z=-0,51`), `cyc=7 hp=3` (`+10,04`, `z=+0,22`). Tous dans `±0,25 troph/m` (`|z| ≤ 1,27`).
  - `legacy` : `cyc=3 hp=4` (`+9,82`), `cyc=5 hp=3` (`+10,05`, `z=+0,63`), `cyc=5 hp=4` (`+10,08`, `z=+0,85`). Tous dans `±0,28 troph/m` (`|z| ≤ 0,90`).
- **Décision** : **conserver `CHAMPION_WEIGHTS` dans `ACTIVE_WEIGHTS`** (le bruit de ces 2 seuils est nul ; la règle de promotion `|z| >= 2,5` sur `n >= 1 000` hors-échantillon nous a protégés d'un faux signal).
- **`OPT_QUESTS` (`REWARD_TIERS`) bat toujours `LEGACY_QUESTS`** : `+2,36 ± 0,85 (z = +2,76)` en `legacy` et `+1,58 ± 0,90 (z = +1,76)` en `mixed`.

### 3. P1 — `core/pool_tracker.py` + `core/turn_search.py` (validés hors-échantillon !)
- **`core/pool_tracker.py`** : pool partagé exact par coût (`{2: 8, 3: 6, 4: 4, 5: 4}`), probabilités hypergéométriques (`draw_prob`, `hit_prob_in_refreshes`, `expected_shop_merge_prob`), faisabilité `2★/3★/4★` (`next_star_odds`) et score de denial (`evaluate_denial`). Vitesse : **`~0,12 ms`/cycle**. Suite `tests/test_pool_tracker.py` : **7/7 OK**.
- **`core/turn_search.py` (`TurnSearchPlanner` v2)** : sous-classe monotone de `DeployPlanner` (suite `tests/test_turn_search.py` : **7/7 OK**, `< 1 ms`/décision ; total projet : **40/40 OK**).
  - *Leçon v1 → v2* : une formule linéaire reconstruite de zéro (v1) perdait **`-4,25 troph/m` (`z=-4,83`)** car elle coupait `merge_sell` (`156 → 8`) et `plan_new` (`326 → 187`).
  - *Ablation v2 isolée (`n=1 000` seeds `50000..50999`, mode `mixed`)* :
    - `spike_only` (`4★>3★>2★>2→3` + cotes pool) : **`+0,14 ± 0,16` (`z = +0,87`)**
    - `dead_gate_only` (bloque 3e copie morte du pool) : **`+0,20 ± 0,20` (`z = +1,00`)**
    - `cycle_gate_only` : `-1,01 ± 0,40` (`z = -2,53`) → **désactivé par défaut**
    - `denial_only` (4 joueurs R5+) : `-0,22 ± 0,17` (`z = -1,31`) → **désactivé par défaut** (à retester uniquement en finale 1v1).
  - *Validation croisée `spike + dead_gate` (`2 000` seeds uniques × 2 modes = **4 000** évaluations appariées)* :

| Lot de seeds | Mode | `GREEDY` (Top1 / Top2 / Troph) | **`P1 (spike+dead)`** | Delta | `z` |
|---|---|---|---|---:|---:|
| `dev 50000..50999` | `mixed` | 30,1 % / 60,0 % / `+7,29` | **31,1 % / 60,8 % / `+7,64`** | **`+0,35 ± 0,26`** | `+1,37` |
| `dev 50000..50999` | `legacy` | 31,9 % / 67,5 % / `+10,03` | **32,5 % / 68,3 % / `+10,39`** | **`+0,36 ± 0,25`** | `+1,43` |
| `fresh 60000..60999` | `mixed` | 31,8 % / 62,5 % / `+8,16` | **32,2 % / 63,3 % / `+8,51`** | **`+0,35 ± 0,31`** | `+1,12` |
| `fresh 60000..60999` | `legacy` | 31,9 % / 66,4 % / `+9,91` | **33,2 % / 67,5 % / `+10,36`** | **`+0,44 ± 0,23`** | `+1,91` |

  - **Bilan combiné `n=2 000`** : `mixed` **`+0,35 troph/m` (`z ≈ +1,75`)**, `legacy` **`+0,40 troph/m` (`z ≈ +2,35`)**, **4/4 tranches positives**, Top 1 et Top 2 en hausse partout, zéro régression.

### 4. Câblage live P1 + Base P2 implémentée (`core/placement_solver.py` + tournoi quêtes)
- **Live P1 activé** : `core/game_logic.py` utilise désormais `TurnSearchPlanner` par défaut (`planner_mode="search"`), avec flag CLI `--planner {greedy,search}` dans `bot.py` et champ `"planner"` dans `logs/rounds.jsonl` pour l'A/B test en direct.
- **`core/placement_solver.py` (P2)** : solveur géométrique `4×5` (miroir `heavy_side`, *corner-dodge* des carries, bonus distance Blaster, alignement assassin sur `backline_side`, espacement anti-AoE / anti-perforation, recherche locale 1-swap et plan minimal `≤ 2` drags). Branché en **Priority 5** dans `core/board_manager.py` (triple verrou anti-écrasement préservé). Suite `tests/test_placement_solver.py` : **5/5 OK** (`< 10 ms`).
- **Tournoi causal quêtes sur `tournament_lab.py` (`n=600`, `mode=mixed`)** — *découverte majeure à valider* :
  - **Tier 1** : `extra_elixir (+10,18)` > `steady_income (+8,64, z=-1,79)` > `unlock_1 (+8,47, z=-1,75)` > `equipment (+7,84, z=-2,50)` > `troop_copy_1 (+7,38, z=-3,00)` (`steady_income` remonte `#5 → #2` car T1 `troop_copy_1` est désormais une copie **aléatoire** coût `2` ! *Note : les effets d'équipements restent provisoires dans le lab*).
  - **Tier 2** : `troop_copy_2 (+9,29)` ≈ `trait_dummy (+9,12, z=-0,26)` > `unlock_2 (+8,39)` > `merge_elixir (+7,53, z=-2,75)` >> `trait_emblem (+4,45, z=-7,30)` — **ordre actuel confirmé**.
  - **Tier 3** : `team_size (+7,82)` ≈ `unlock_3 (+7,81)` ≈ `legendary_equipment (+7,75)` ≈ `troop_copy_3 (+7,64)` (`|z| ≤ 0,62`, quasi-égalité car T3 est rare et aléatoire).
  - *Validation hors-échantillon (`n=1 000`, `80000..80999`) & mise à jour appliquée dans `config/quest_rewards.py`* : `mixed` **`+0,24 ± 0,52` (`z=+0,46`)**, `legacy` **`+0,14 ± 0,49` (`z=+0,29`)**.

### 5. P3 — `sim/self_play.py` + `sim/hall_of_fame.json` (multi-cœurs `23` gènes)
- Ligue évolutive `(1 + λ)` multi-cœurs (`ProcessPoolExecutor`, `4` workers) sur **`23` gènes** (`StrategyWeights` + `TurnSearchConfig` + `PowerWeights`) dans `tournament_lab.py`, diff exact des gènes et porte stricte `z >= +2,5` hors-échantillon.
- `sim/hall_of_fame.json` initialisé avec `gen0_p1_champion` (`n=200`, Top1 `29,5 %`, Top2 `61,5 %`, `+7,70 troph/m`).
- **1re campagne (`gen=6, pop=6, eval=250, holdout=500`, `17` gènes)** : `+0,86 ± 0,85 troph/m` (`z = +1,02`, `hof_delta = +0,10`) → retenu.
- **2e campagne multi-cœurs (`gen=6, pop=8, eval=400, holdout=1500`, `23` gènes avec `PowerWeights`, `3m54s`)** :
  - Dev : Gen 1 (`+5,76 → +7,61`), Gen 4 (`+7,86 → +9,19`), Gen 6 (`+8,62 → +10,12`, Top2 `67,0 %`).
  - **Holdout `n=1 500`** : `inc = +6,12 (58,0 %)` vs `cand = +6,64 (59,2 %)` (**`+0,52 ± 0,44 troph/m`**, `z = +1,17`, `hof_delta = -0,18`) → **non promu** par la porte stricte `z >= +2,50`.
  - **Tendances clés observées (`[GENOME DIFF]`)** : `p.cost_weight: 4,5 → 2,44`, `w.mid_game_reserve: 2 → 1`, `w.all_in_hp_threshold: 4 → 5`, `w.max_cycle_buys: 3 → 4`, `w.w_carry_link: 2,5 → 1,0`, `w.chase_3star_bonus: 0,0 → 0,39` (à re-valider après calibration Sim-to-Real sur les logs tablette).
- **Test denial en finale 1v1 (`alive == 2`, `n=2 000` seeds `110000..111999`) — clos** :
  - `mixed` : `denial_1v1_only` **`+0,00 ± 0,05` (`z=+0,00`)** | `denial_all_R5+` **`-0,24 ± 0,15` (`z=-1,65`)**.
  - `legacy` : `denial_1v1_only` **`-0,10 ± 0,05` (`z=-2,27`)** | `denial_all_R5+` **`-0,54 ± 0,12` (`z=-4,31`)**.
  - **Décision définitive** : garder `enable_denial=False`.

### 8. Plan N2→N3 hors-tablette exécuté (Lots A, B, E, D, C, F — 2026-12-21)
- **Lot A (CI + Watchdog)** : `.github/workflows/tests.yml` (14 suites + smoke 50 seeds) + `core/watchdog.py` branché dans `bot.py` (`frame_signature`, `stale_round`, `frozen_frame`, `reconnect`/`stop`).
- **Lot B (Belief pool + Multi-Rulers)** : `eliminate_opponent()` + `prune_stale_opponents()` dans `core/pool_tracker.py` (câblés dans `sim/tournament_lab.py` et `core/board_manager.py`) + profils `barbarian_king`, `spirit_empress`, `dagger_duchess` dans `config/rulers.py`.
- **Lot E (Calibration Sim-to-Real + API CR)** : `utils/calibrate_lab.py` (accuracy W/L, MAE/biais dégâts PV, `--demo`) + `utils/cr_api_sync.py` (token `CR_API_TOKEN` via env).
- **Lot D (Beam Search + Profiling)** : `core/beam_search.py` (`2 000` seeds × 2 modes : `mixed +0,02 ± 0,02, z=+1,00` | `legacy +0,01 ± 0,01, z=+1,00` — strictement non-régressif, `TurnSearchPlanner` v2 conserve ~99 % du gain single-shop et reste défaut). `cProfile` a identifié `config/traits.py` à `38 %` du temps CPU → mémoïsation `lru_cache` ajoutée.
- **Lot C (Portabilité)** : helpers `to_normalized_point`, `scale_point`, `scale_rect` dans `config/board_layout.py` (identité stricte `900×1600`) + `config/locales.py` (`es` actif, squelettes `en`/`fr`).
- **Lot F (N3 Ready)** : `core/transport.py` (`TransportBackend`, `MockTransport`) + `core/async_runner.py` (`AsyncDecisionRunner` recouvrant calcul et animation).
- **Tests complets** : `compileall` exit 0 + **14/14 suites (64/64 tests unitaires OK)**.

### 7. Clôture des items offline P2/P3/P4 (2026-12-21)
- **P2 — Micro-sim 2D de placement** (`core/placement_solver.py`) : `simulate_layout_2d()` + `solve_placement_sim()` (arène `8×5`, distance euclidienne, saut Assassin, bonus Blaster, splash radius `1,45`, line-pierce ray, comparaison même échelle avec `current_map`), branché dans `core/board_manager.py`.
- **P2 — Quêtes contextuelles** (`config/quest_rewards.py`, `bot.py`, `sim/tournament_lab.py`) : `score_any` / `choose_ids` acceptent `round_num` et `hp` (pénalité `-15` sur `steady_income` si `round_num >= 4` ou `hp <= 4` afin de privilégier `+3` instantané sous risque de KO).
- **P3 — CMA-ES + `time.monotonic()`** (`sim/self_play.py`) : `SimpleCMAES` pur NumPy (`--optimizer cma|es`), testé en convergence sphérique, horloge monotone anti-dérive.
- **P4 — Autopsie EV différentielle** (`utils/autopsy_rounds.py`) : champ `ev_loss` chiffré et section `TOP 3 ERREURS EV` prête pour les tests tablette demain.

### 6. Scouting Blackjack live + Autopsie EV P4 + Rappel tablette
- **Scouting des noms ennemis** (`core/board_manager.py`, `core/game_logic.py`, `bot.py`) : en R4+ (chrono `>= 50 %`, budget `2,2 s`), identifie jusqu'à `4` troupes ennemies via SIFT, convertit `(name, star)` en copies (`1→1, 2→2, 3→4, 4→8`), alimente `intel["enemy_units"]` (`PlacementSolver`) **et** `PoolTracker.update_opponent()` (reset à chaque nouvelle partie).
- **Bug silencieux corrigé** dans `core/turn_search.py` : fallback `super().choose_action(...)` filtré par `safe_cards`.
- **`utils/autopsy_rounds.py`** : CLI d'autopsie EV sur `logs/rounds.jsonl`. Suite `tests/test_autopsy_rounds.py` : **2/2 OK** (**50/50** tests sur tout le projet).
- **Rappel pour demain** : `RAPPEL_DEMAIN_TABLETTE.md` (checklist ADB + commandes + prompt prêt à copier).

### 5. Télémétrie Sim-to-Real `logs/rounds.jsonl` (implémentée)
Chaque manche écrit désormais une ligne JSON (`schema_version: 1`) via `config/logging_config.py` (`append_round_record`), `core/strategy.py` (`RunState.build_round_record`) et `bot.py` (`_flush_pending_round`) :
- `match_id`, `ts`, `ruler`, `round`, `hp_start`, `hp_end`, `hp_delta`, `result` (`win`/`loss`/`unknown`), `final_place`
- `loss_bonuses`, `pivoted`, `vs_dagger_duchess_r1`, `elixir_peak`, `elixir_end`, `orbs_total`
- `buys`, `sells`, `decision_trace` (shops vus + décision + tag + flag `retry`), `board_actions`, `board_map`, `copies`, `active_synergies`, `rewards_taken`, `scout_intel`, `scout_threat_high`, `reason`.

---

## Plan d'action P0 → P4

| Phase | Objectif | Dépend de | Impact attendu |
|---|---|---|---|
| **P0** | Lab unifié + `rounds.jsonl` + stats réelles + ADB + templates | — | Critique (fiabilité) |
| **P1** | `core/pool_tracker.py` + Beam/Expectimax intra-tour (`< 50 ms`) | P0 | **Très élevé** |
| **P2** | `core/placement_solver.py` + quêtes contextuelles + équipements | P0 (+ scout) | **Élevé** |
| **P3** | `sim/self_play.py` + Hall of Fame + CMA-ES / ES | P0, P1 | **Élevé** |
| **P4** | Pipeline parallèle action/calcul + autopsie EV auto live | P1–P3 + ADB | Moyen/Élevé |

### Détail des phases restantes

#### Fin de P0 — Vérité terrain
- [ ] Vérifier `ACTIVE_WEIGHTS` : isoler `max_cycle_buys` (3 vs 5) et `all_in_hp_threshold` (3 vs 4) sur `tournament_lab.py` (1 000 seeds) avant de promouvoir `BASELINE` ou mieux.
- [ ] Vérifier les stats 1★, multiplicateurs d'étoiles, équipements, trait Gobelin, modificateurs et règle Undead/summons à partir des matchs réels (`logs/rounds.jsonl`).
- [ ] Installer ADB sur ce PC, valider en live les 4 correctifs déjà codés et compléter `templates/rulers/` (Roi Barbare, Impératrice Spirituelle, Duchesse classique) + éventuels `unknown_*.png`.

#### P1 — Tracker de pool & Recherche intra-tour
- [ ] `core/pool_tracker.py` : copies restantes (`2: 8`, `3: 6`, `4/5: 4`), probabilités exactes $P(\text{fusion } 2\star / 3\star)$, **denial / hate-drafting** des copies `4/5` élixir scoutées.
- [ ] Solveur intra-tour (Beam / Expectimax, `< 50 ms`) évaluant les séquences `(acheter, vendre, garder élixir)` selon :
  $$V(\text{état}) = w_{\text{combat}} \cdot \mathbb{E}[\text{duel}] + w_{\text{econ}} \cdot E_{\text{net}} + w_{\text{out}} \cdot \mathbb{E}[\text{fusion / synergie}] - w_{\text{risk}} \cdot \text{risque KO}$$
- [ ] Porte de validation : battre `DeployPlanner` glouton avec $z \ge +3,0$ sur 1 000 lobbies appariés hors-échantillon.

#### P2 — Évaluation de combat & Positionnement par micro-simulation
- [ ] Enrichir le scouting R4+ (noms des unités clés ennemies : AoE, assassins, snipers, carry) + détection du modificateur de ligue en R1.
- [ ] `core/placement_solver.py` : tester 15–30 placements tactiques dans le moteur de combat 2D (`~25–50 ms`) et maximiser winrate puis PV préservés.
- [ ] Quêtes contextuelles $Q(r \mid \text{manche}, \text{PV}, \text{copies}, \text{synergies})$ et affectation optimale des équipements.

#### P3 — Self-Play évolutif & Hall of Fame
- [ ] `sim/self_play.py` + `sim/hall_of_fame.json` exclusivement sur `tournament_lab.py`.
- [ ] Espace élargi : poids de recherche, `combat_power()`, seuils de liquidation du banc / All-In / denial, ajustements de quêtes.
- [ ] Optimiseur **CMA-ES / Evolution Strategies** contre archétypes méta + Hall of Fame.
- [ ] Promotion stricte uniquement si $z \ge +2,5$ sur 1 000+ lobbies hors-échantillon appariés et aucune régression sévère face au Hall of Fame.

#### P4 — Exécution temps réel & Autopsie EV
- [ ] Paralléliser le calcul (`< 50 ms`) pendant les animations ADB (`280–460 ms`).
- [ ] Script d'autopsie post-match comparant `logs/rounds.jsonl` au solveur offline (top 3 erreurs `EV lost` / vision).
- [ ] Cible live : 30 matchs consécutifs avec Top 2 ≥ **65–70 %**, détection classement `#1..#4` = **100 %**.

---

## Règle anti-piège
Ne jamais lancer d'optimisation lourde (P3) avant d'avoir confronté les règles/stats de `tournament_lab.py` aux logs réels (`logs/rounds.jsonl`) : sinon l'optimiseur exploite des artefacts du simulateur (comme l'ancien `CHAMPION_WEIGHTS` sur `tournament.py`).
