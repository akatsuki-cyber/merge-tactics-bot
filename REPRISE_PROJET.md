# Guide de Reprise — Merge Tactics Bot (Saison 12, Roi Royal)

> **Comment reprendre ce projet dans un nouvel Antigravity (sur un autre PC) :**
> Ouvre le dossier `merge-tactics-bot` (synchronisé depuis Google Drive) comme workspace dans Antigravity, puis envoie simplement :
>
> *« Lis `REPRISE_PROJET.md` en entier avant de modifier quoi que ce soit, vérifie que l'environnement Python et les tests unitaires passent, puis on continue le projet ensemble (en français). »*

---

## 1. Contexte & Règles de travail
- **Projet de base** : fork local fortement amélioré de [`AdriaGual/merge-tactics-bot`](https://github.com/AdriaGual/merge-tactics-bot) (bot OpenCV + ADB pour *Clash Royale : Merge Tactics*, **Saison 12**, patch d'équilibrage du **8 décembre 2026**).
- **Langue du jeu** : **Espagnol** (`Fase de despliegue`, `Fase de batalla`, `Batalla`, `Vender`, `Jugar de nuevo`, `Abandonar`).
- **Leader joué** : **Roi Royal** (`royale_king` — *Royal Commission* : `+4` à `+8` élixir doré par défaite, Quêtes de Leader à `3 / 6 / 9 PV` perdus).
- **Appareil Android** : tablette **Xiaomi / Redmi Pad Pro** (`2405CRPFDG`, résolution physique `1600x2560`). Le lanceur `run_tablet.py` passe automatiquement la tablette en `900x1600` (résolution attendue par la vision du bot) et **restaure toujours** `wm size reset` (`1600x2560`) à l'arrêt (`atexit` / `finally` / `Ctrl+C`).
- **Exigences de l'utilisateur** :
  - Répondre en **français**, de façon concise et rigoureuse.
  - Toujours **lire les fichiers avant de les modifier** et rester fidèle à l'architecture modulaire (`config/`, `core/`, `sim/`, `tests/`, `utils/`).
  - Toujours valider les modifications avec `py_compile`, les tests unitaires (`tests/test_strategy_sim.py` + `tests/test_stats_report.py`) et — pour les changements de stratégie — des validations hors-échantillon sur le simulateur v2.
  - Après chaque partie test sur tablette (surtout si < Top 2), faire une **autopsie complète des logs + capture d'écran de fin** et lister tous les bugs à corriger.

---

## 2. Installation rapide sur le nouveau PC

Le dossier `.venv` Windows du premier PC ne fonctionne généralement pas après transfert Google Drive (chemins absolus différents). Sur le nouveau PC (Windows PowerShell) :

```powershell
cd "<chemin>\merge-tactics-bot"
# 1. Recréer l'environnement virtuel si nécessaire
Remove-Item -Recurse -Force .venv -ErrorAction SilentlyContinue
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Vérifier que les 11 tests unitaires passent hors-ligne (sans tablette)
.\.venv\Scripts\python.exe tests\test_strategy_sim.py
.\.venv\Scripts\python.exe tests\test_stats_report.py

# 3. Vérifier le tableau de bord stats sur les 6 matchs déjà enregistrés
.\.venv\Scripts\python.exe utils\stats_report.py

# 4. Vérifier ADB (quand la tablette est branchée en USB avec débogage USB actif)
adb devices
```

> **Note** : les 39 portraits de cartes téléchargés sont déjà mis en cache dans `debug_images/cards/raw/`, et tous les templates calibrés sont dans `templates/`. Si `adb` n'est pas dans le `PATH`, vérifier `config/paths.py`.

---

## 3. Architecture complète du projet

### Lanceurs rapides (double-clic Windows)
| Fichier | Rôle |
|---|---|
| `run_tablet.py` | Passe la tablette en `900x1600`, lance `bot.py`, restaure `1600x2560` à la sortie |
| `lancer_1_partie.bat` | Lance 1 partie complète (`--ruler royale_king --matches 1`) avec arrêt auto à l'écran de fin |
| `lancer_bot.bat` | Lance le bot en continu (`--ruler royale_king`) |
| `lancer_tests.bat` | Lance toute la suite de tests unitaires + simulateur 100 matchs |
| `voir_stats.bat` | Affiche le tableau de bord CLI (`utils/stats_report.py`) sur `logs/matches.log` |
| `reinitialiser_tablette.bat` | Force `adb shell wm size reset` en cas de coupure brutale |

### Modules principaux
- **`bot.py`** : boucle principale (`deploy` / `battle` / fin de match), collecte d'orbes en batch, réclamation des quêtes de leader avec suivi du palier `T1/T2/T3` + `copies=state.copies` + enchaînement back-to-back si 2 paliers débloqués d'un coup, scouting R4+, lecture automatique du classement final `#1..#4` (`results_placement`), journalisation garantie sans doublon dans `logs/matches.log`.
- **`core/adb_controller.py`** :
  - Capture ultra-rapide `exec-out "screencap | gzip -1"` + `zlib.decompress` (`~2,3×` plus rapide que le raw RGBA, `~0,30s` en `900x1600`), fallback automatique raw/PNG.
  - `tap_and_screenshot()` et `swipe_and_screenshot()` : fusionnent l'action + attente + capture en **1 seul appel ADB** (supprime un spawn Windows `adb.exe` + shell Android à chaque achat/vente).
  - `tap_many()` pour ramasser plusieurs orbes en 1 appel.
- **`core/card_identifier.py`** :
  - Limité par défaut aux **29 troupes actives Saison 12**, images redimensionnées à max `200px`, `SIFT(nfeatures=180)`, pré-tri par histogramme HSV (`0,1ms`) + `BFMatcher` local thread-safe.
- **`core/board_state.py`** (`BoardReader`) :
  - `shop_cards()` : identifie les **3 cartes du shop en parallèle** (`ThreadPoolExecutor(3)`) en **`48–64 ms`** (vs `255 ms` avant) avec détection de la flèche verte de fusion (`is_merge`).
  - `orbs()` : calibré sur `ORB_ARENA_RECT = (145, 610, 725, 1225)` avec masques HSV rejetant l'herbe verte.
  - `player_hp()` : lit les PV exacts (`1..10`) sur la barre cyan en haut.
  - `deploy_time_ratio()` : lit en `0,2 ms` la fraction (`0.0..1.0`) de la barre de chrono cyan en bas (`y = 98.8%`) — fonctionne sur les manches courtes (20s) comme longues (40s).
  - `quest_icon()` : détecteur d'éclat doré indépendant des chiffres (`QUEST_GOLD_MIN_RATIO = 0.14`, marche pour `3/6`, `4/6`, `6/9`, `9/9`).
  - `reward_options()` : template + SIFT sur `templates/rewards/*.png` + reconnaissance SIFT de `troop_copy:<nom>`.
  - `board_units()` / `bench_units_detected()` / `occupied_bench_slots()` (`BENCH_EMPTY_WOOD_THRESHOLD = 0.84`) / `is_hex_empty()` (seuil `82 %` herbe verte — vide = `87–100 %`, occupé = `20–72 %`).
  - `_classify_star()` : ROI strictement à gauche de la barre (`bar_x - 2`) et bronze (`H=6..17`) vérifié avant argent (`2★`) — lit correctement les étoiles alliées ET ennemies (`2★`/`3★`) sans confusion avec les barres rouges ni les armures grises (`PEKKA 1★`).
  - `top_bar_matchup()` : repère notre carte (halo cyan) et celle du **prochain adversaire** (halo rose/rouge).
  - `enemy_units_detected()` : détecte les unités ennemies (barres rouges + étoiles) lors du scouting.
  - `next_opponent_ruler()` : identifie le leader adverse sur le portrait rose via `templates/rulers/*.png` (actuellement `dagger_duchess.png`, `107` inliers, `0/19` faux positif).
  - `results_placement()` : lit notre classement exact (`1..4`) sur l'écran des résultats via la ligne dorée (`53 %` or vs `< 2 %`).
- **`core/strategy.py`** (`RunState`, `DeployPlanner`) :
  - Courbe Roi Royal : perte contrôlée R1 (`1` achat `<= 3` élixir max) + pivot permanent verrouillé en R2 (`state.pivoted = True`), sauf si **Duchesse des Dagues détectée en R1** (`vs_dagger_duchess_r1 = True` → plein tempo R1 pour lui casser sa quête de victoire rapide !).
  - Moteur économique Gobelin à lances (`spear_goblin` : achète 2 / vend 2 = cycle gratuit ; 2★ vend 5 + 1 fusion = `+2` profit pur !), `merge_sell`, interdiction absolue Tier D (`royal_ghost`), protection anti-piège `3★` (n'achète pas de 5e copie morte).
  - Priorité **`-1` absolue** sur les **3★ immédiates (`copies == 3`)** dans le shop avec `allow_any_1star=True` (autorise la vente de n'importe quelle 1★ du banc pour financer une 3★).
  - **Vente éclair (`fast-swipe`)** sur les cartes `[cycle]` / `[spear_cycle]` : repère l'unique nouvelle case occupée (`occ_after - occ_before`) et glisse vers le bas en `280ms` + vérification élixir (fallback bouton `Vender`).
  - Liquidation du banc mort en fin de partie (All-In / R5+), coupure des cycles payants à `< 18 %` chrono, réserve des `13 %` derniers du chrono pour `BoardManager` si une `2★+` attend sur le banc (sauf 3★ immédiate autorisée jusqu'à `3 %`).
- **`core/board_manager.py`** (`BoardManager`) :
  - `scout_next_opponent()` : en R4+ (si chrono `>= 45 %`), clique le portrait rose, scanne `heavy_side` / `backline_side` / `enemy_power` (déclenche `scout_threat_high` → All-In si l'ennemi nous domine), puis revient immédiatement sur notre plateau.
  - **Triple verrou anti-remplacement 2★/3★** : `occupied_hexes` inclut toutes les cases où `is_hex_empty() == False`, `eff_f_star = max(fu.star, state.star(name))` en Step 2 & Step 3, et `used_board_hexes` respecté.
  - Drags centrés sur le buste (`y - 25`), durée `460ms`, **vérification visuelle + retry auto `560ms`** après chaque `star swap`.
  - Contre-placement dynamique : tanks face à `heavy_side`, carry distance dans le coin opposé (`counter-dodge`), assassins alignés sur `backline_side`.
- **`config/`** :
  - `strategy_weights.py` & `rulers.py` : poids **Champion v2** validés sur 3 500 matchs simulés (`rk_loss_rounds=1`, `rk_r1_max_buys=1`, `rk_r1_max_cost=3`, `mid_game_reserve=2`, `max_cycle_buys=3` [+3 en All-In], `rich_high_cost_mid=8`, `all_in_hp_threshold=4`, `chase_3star_bonus=0.0`).
  - `quest_rewards.py` : classement optimal par palier issu du tournoi causal v2 + malus `-35` si la troupe est déjà `3★` (`copies >= 4`) et ne peut pas finir `4★` (`+15` si ça finit `4★`, `+12` si ça finit `3★`).
  - `unit_roles.py` : rôles `front`/`mid`/`back`, `PREFERRED_HEXES`, `combat_power()` (`4.5 * cost`, `S:16, A:12, B:7, C:0, D:-15`).
  - `unit_costs.py`, `traits.py`, `target_comp.py`, `season_tier.json`, `board_layout.py`, `logging_config.py`.
- **`sim/tournament.py`** : **Simulateur v2 Haute-Fidélité** (~85 lobbies 4 joueurs / seconde) :
  - 29 troupes Saison 12 avec vraies stats 1★ + capacités signatures (saut+stun Méga Chevalier, slash P.E.K.K.A, cloak Reine des Archers, pancake chronométré Mini P.E.K.K.A 12/10/8/6s, bombe Squelette Géant, AoE/perforations, poison % PV max, invocations, élixir Gobelin).
  - Vraies valeurs des 12 traits (patch 8 déc. : Ace 8/15/30%, Clan 30/50/100% 3s, Noble 15/30/60%, Tank immunité CC, etc.).
  - Vrais équipements (Bouclier de la Vierge, Lance du Prince, Pot du Bûcheron, Dague de la Duchesse...) + Trait Dummy (950 PV + 2 traits).
  - Lobby méta 4 joueurs : Candidat Roi Royal vs **Roi Barbare** (+1 Clan + +15% vitesse/manche perdue) vs **Impératrice Spirituelle** (+1/fusion plafonné à 5/manche) vs Miroir Roi Royal.
- **`utils/stats_report.py`** : tableau de bord CLI sur `logs/matches.log` (KPIs, tendance, top synergies/troupes/quêtes, diagnostics automatiques, filtres `--last`/`--ruler`/`--since`, export `--csv`, mode `--demo`).
- **`tests/`** : `test_strategy_sim.py` (7 tests + sim 100 matchs) et `test_stats_report.py` (4 tests) — **11/11 OK**.

---

## 4. Résultats clés déjà obtenus

### Simulateur v2 (validation stricte hors-échantillon sur 3 000 + 500 matchs inédits)
| Configuration | Top 1 | Top 2 | Place moy. | Trophées / match |
|---|---:|---:|---:|---:|
| Ancienne config v1 + anciennes quêtes | 28,0 % | 59,6 % | 2,28 | `+6,77` |
| Baseline + anciennes quêtes | 28,6 % | 62,4 % | 2,22 | `+7,98` |
| **Champion v2 + Quêtes optimisées** | **31,4 %** | **64,2 %** | **2,16** | **`+9,06` (`+2,29`, `z ≈ +4,9`)** |

**Ordre optimal prouvé des Quêtes de Leader (Tournoi causal 600 / 600 / 1 500 lobbies appariés)** :
- **Palier 1 (3 PV perdus)** : `extra_elixir (60)` > `equipment (50)` > `troop_copy_1 (40)` > `unlock_1 (30)` > `steady_income (20)`
- **Palier 2 (6 PV perdus)** : `troop_copy_2 (60)` > `trait_dummy (50)` > `unlock_2 (40)` > `merge_elixir (30)` > `trait_emblem (20)`
- **Palier 3 (9 PV perdus)** : `troop_copy_3 (60)` > `team_size (50)` > `legendary_equipment (40)` > `unlock_3 (30)`

### Templates de récompenses & leaders déjà calibrés
- `templates/rewards/` : `equipment.png`, `equipment_axe.png`, `equipment_lance.png`, `equipment_potion.png`, `extra_elixir.png`, `merge_elixir.png`, `steady_income.png`, `trait_dummy.png`, `trait_emblem.png`, `trait_emblem_noble.png`, `trait_emblem_warrior.png`, `troop_copy_3.png`, `unlock_1.png` (+ marqueurs `quest_icon.png`, `panel_close.png`).
- `templates/rulers/` : `dagger_duchess.png` (skin ruban rouge).

### Bilan live sur tablette (`logs/matches.log` — 6 matchs)
- Progression nette sur les 3 derniers matchs : **`5,33` troupes `2★+`** moyennes (vs `3,67` au début), **`30,0` orbes/match**, jusqu'à **2 troupes `3★` + 7 déplacements plateau + 0 timeout** sur le Match #6 (mode Turbo).
- **Point encore à franchir en live** : nos matchs enregistrés finissent encore souvent **3e** (notamment à cause de petits bugs corrigés après le Match #6 : Quête #3 bloquée par le cooldown quand `-6 PV` d'un coup, `PEKKA 1★` confondu avec `2★`, `equipment_lance` manquant, `fast-swipe` trop rapide à `180ms`). Ces 4 correctifs sont **déjà codés et testés**, prêts à être validés en live !

---

## 5. Prochaines étapes prévues

1. **Construire la boucle d'autotuning par Self-Play (`sim/self_play.py` + `lancer_autotuning.bat`)** *(dernière idée demandée par l'utilisateur)* :
   - Ligue Évolutive + **Hall of Fame** (`sim/hall_of_fame.json`) où le bot joue contre ses propres versions précédentes + des adversaires méta évolutifs (Roi Barbare, Impératrice Spirituelle, Duchesse des Dagues).
   - **Élargir l'espace de décision mutable** (ne pas se limiter aux 15 poids actuels : exposer aussi les seuils de liquidation du banc, le bonus `4-traits` vs `2-traits`, les poids `combat_power`, le seuil de poursuite `3★`, et la gestion des modificateurs comme *Pandora's Bench*).
   - Promotion stricte uniquement si `z >= +2.0` sur 500–1 000 matchs hors-échantillon.
2. **Valider les derniers correctifs en live sur la tablette** (`lancer_1_partie.bat`) :
   - Vérifier l'enchaînement Quête #2 + #3, le `fast-swipe` à `280ms`, la détection de `equipment_lance`, et viser **Top 1 / Top 2 régulier**.
   - Si une nouvelle icône de quête inconnue apparaît (`debug_images/rewards/unknown_*.png`, signalé par `voir_stats.bat`) ou le skin classique de la Duchesse des Dagues, l'ajouter dans `templates/rewards/` ou `templates/rulers/`.
3. **Alimenter la boucle Sim-to-Real** : utiliser les statistiques de `voir_stats.bat` (`logs/matches.log`) pour comparer les compos/placements réels au simulateur et affiner le jeu.
