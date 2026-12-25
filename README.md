# Merge Tactics Bot & Control Dashboard

> **Bot autonome pour *Clash Royale : Merge Tactics* (Saison 12, Roi Royal)** + **Dashboard Desktop Windows natif (`v1.0.0`, Tauri v2)**.
> *Note honnête* : le **Dashboard v1.0.0** (Mode Joueur grand public + Mode Développeur sécurisé) est fonctionnel et distribuable en `.exe` ; le **moteur de jeu live** (UI espagnole `900×1600` via USB/ADB + `scrcpy`) reste en optimisation continue pour réduire l'écart simulation → terrain.

![Dashboard](https://img.shields.io/badge/Dashboard-Tauri%20v2%20%7C%20v1.0.0-38BDF8.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![ONNX](https://img.shields.io/badge/Vision-ONNX%200--tap-purple.svg)
![Tests](https://img.shields.io/badge/Tests-280%2F280-brightgreen.svg)

---

## Démarrage rapide

### Option A — Mode Joueur (Dashboard Windows `.exe`, recommandé)
1. Télécharge `merge-tactics-dashboard.exe` depuis les artifacts/Releases GitHub (compilé automatiquement par [`.github/workflows/build-tauri-exe.yml`](.github/workflows/build-tauri-exe.yml)) et place-le dans le dossier du projet.
2. Branche ta tablette / ton téléphone Android en **USB** (débogage USB activé) avec *Clash Royale* ouvert en **espagnol** sur l'accueil *Merge Tactics* (bouton **Batalla** visible).
3. Double-clique sur `merge-tactics-dashboard.exe` :
   - Choisis exactement le nombre de parties (`1..999` ou `Non-stop`).
   - Clique sur **Lancer** (tu peux **Mettre en pause**, **Reprendre**, **Arrêter** ou **Restaurer l'écran** en 1 clic).
   - Appuie sur **`Ctrl+Shift+D`** (ou clique sur **`Mode Dev`**) pour ouvrir le Mode Développeur protégé par mot de passe (Console live, Statistiques, Historique Bugs en synchro live, Paramètres).

Guide complet : **[`docs/DASHBOARD_GUIDE.md`](docs/DASHBOARD_GUIDE.md)**.

### Option B — Ligne de commande / Développeur (Windows PowerShell)
```powershell
# 1. Installer les dépendances Python dans .venv
pip install -r requirements.txt

# 2. Lancer une session bornée sur tablette (force 900x1600 puis restaure l'écran)
.\.venv\Scripts\python.exe run_tablet.py --matches 5

# 3. Suite complète de vérifications & tests
.\.venv\Scripts\python.exe -m compileall -q bot.py run_tablet.py config core sim ml tests utils
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py"

# 4. Auto-audit des 5 derniers matchs + synchro automatique du registre de bugs
.\.venv\Scripts\python.exe utils\auto_audit.py --last 5 --sync-bugs
```

*(Des raccourcis Windows `.bat` prêts à l'emploi sont rangés dans [`scripts/`](scripts/).)*

---

## Organisation du projet

```text
├── dashboard-tauri/   # Application desktop Windows v1.0.0 (Tauri v2 + React/TS/Tailwind + Rust)
├── bot.py             # Boucle principale (phases, orbes, quêtes, .pause/.stop, [PROGRESS])
├── run_tablet.py      # Lanceur tablette USB (900×1600 -> restauration garantie wm size reset)
├── core/              # IA (Expectimax, TurnSearch, Surrogate, ICM), Vision ONNX/OpenCV, FlightRecorder
├── config/            # Données Saison 12, traits, quêtes, modificateurs, géométrie 900×1600
├── data/              # Registre structuré des bugs (`bugs_registry.json`) synchronisé en direct
├── docs/              # Documentation (`DASHBOARD_GUIDE.md`, `ARCHITECTURE.md`)
├── scripts/           # Raccourcis Windows (.bat) : lancement, tests, stats, auto-audit, reset écran
├── sim/               # Simulateur 4 joueurs & benchmarks hors-échantillon (`tournament_lab.py`)
├── ml/ & models/      # Entraînement & modèles (`combat_surrogate.npz`, ONNX)
├── utils/             # Auto-audit (`auto_audit.py`), statistiques (`stats_report.py`), outils calibration
└── tests/             # 36 suites de tests unitaires (`unittest`)
```

Architecture détaillée : **[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)**.

---

## Points techniques clés

- **Transport & Vision** : flux H.264 `scrcpy` + contrôle binaire bas niveau (fallback ADB), perception hybride **ONNX 0-tap** (29 classes + YOLO) et détection 1★–4★ / Ghost Round / modificateurs Saison 12.
- **Décision & Simulation** : `ExpectimaxPlanner` + surrogate neuronal pur NumPy (`91,46 %` holdout W/L) + `PoolTracker` hypergéométrique + ICM 4 joueurs + solveur de placement 2D.
- **Observabilité & Qualité** : `FlightRecorder` asynchrone (keyframes JPEG annotées + `events.jsonl`), `auto_audit.py` à 10 invariants P0–P2 synchronisé en direct avec l'onglet **Historique Bugs** du dashboard sans jamais recompiler l'`.exe`.
- **Sécurité & Confidentialité** : fonctionnement 100 % local, aucune base SQL, hash PBKDF2-HMAC-SHA256 (`100 000` itérations) + anti brute-force pour le Mode Développeur, aucun secret ni fichier personnel suivi dans Git (voir `.gitignore`).
