# Guide du Dashboard — Merge Tactics Control v2.0.0

Application desktop Windows native (**Tauri v2** + React/TypeScript + backend Rust) conçue pour piloter le bot avec une empreinte RAM/CPU minimale.

---

## 1. Mode Joueur (vue par défaut — grand public)

Pensé pour un joueur qui ne veut voir **aucun jargon technique** :

- **Contrôles immédiats** : boutons **Lancer**, **Pause / Reprendre** (suspend réellement `bot.py` via `logs/.pause`) et **Arrêter** (arrêt coopératif via `logs/.stop` avec garantie de restauration de la résolution tablette `wm size reset`).
- **Nombre exact de parties** : sélecteur `−` / champ numérique `1..999` / `+` + raccourcis `1`, `3`, `5`, `10`, `Non-stop`.
- **Suivi en direct pendant le match** : phase courante (*Achats & placement*, *Combat en cours*, *Transition de manche*, *Pause*), numéro de partie, Round, PV, barre d'avancement et delta trophées (`+XX` / `-XX`) synchronisés en temps réel.
- **Laboratoire · Contre-Placement** : accessible en 1 clic via le bouton *Laboratoire (dernière défaite)* — rejoue automatiquement ta dernière manche perdue sur une grille 8×5, calcule le placement optimal + meilleur porteur d'équipement via FastFight 2D Hex, et permet de déplacer tes cartes en mode bac à sable pour re-simuler instantanément.
- **3 vérifications simples** : détection USB automatique toutes les 5 secondes à l'arrêt, rappel jeu en espagnol sur *Batalla*, statut réactivité, plus un bouton **Restaurer l'écran** en 1 clic si la tablette est restée en `900×1600`.
- **Assistant premier lancement** : si l'`.exe` est déplacé hors du dossier du bot, un bandeau propose d'indiquer le dossier contenant `run_tablet.py` sans passer par la configuration développeur.

---

## 2. Mode Développeur (protégé par mot de passe)

Accessible via le bouton **`Mode Dev`** (barre de titre) ou le raccourci clavier **`Ctrl+Shift+D`**.

### Sécurité & authentification
- **Hash cryptographique PBKDF2-HMAC-SHA256** (`100 000` itérations, sel CSPRNG `16` octets, comparaison en temps constant `subtle::ConstantTimeEq`) vérifié 100 % côté Rust (`src-tauri/src/dev_auth.rs`).
- **Anti force brute** : verrouillage `30 s` après `5` tentatives échouées.
- **Anti-XSS / Anti-SQLi** : aucune base SQL, CSP strict (`script-src 'self'; object-src 'none'`), validation stricte des caractères de contrôle, zéro écho de la saisie dans les erreurs.
- **Mot de passe personnel** : modifiable dans **Paramètres → Sécurité du Mode Développeur**, stocké hors Git dans `config/dev_auth.json` *(pensez à remplacer le mot de passe initial dès la première utilisation)*.
- **Verrouillage automatique** : l'application démarre toujours en Mode Joueur et se reverrouille dès le retour en Mode Joueur.

### Les 6 onglets Développeur
1. **Vue globale** : barre de contrôle rapide, 5 KPIs (`Parties`, `Winrate Top 2`, `Série`, `Session`, `Trophées est.`), prérequis détaillés (`Python .venv`, `run_tablet.py`, `ADB`, `scrcpy`, `Modèles ONNX/Surrogate`), bouton **Auto-Audit** et flux récent.
2. **Console live** : terminal temps réel (`stdout`/`stderr`), filtres par niveau (`ALL/INFO/WARN/ERROR/DEBUG`), recherche, auto-scroll, copie et export fichier.
3. **Historique & Stats** : courbe d'évolution du Winrate Top 2 (`Recharts`) et tableau détaillé des parties (`logs/matches.log`).
4. **Laboratoire (`Ctrl+4`)** : replay & optimiseur de contre-placement sur les manches perdues récentes (`utils/lab_replay.py` + FastFight Rust v2), avec plateau 8×5 interactif.
5. **Historique Bugs** *(synchronisé en direct sans jamais recompiler l'`.exe`)* :
   - Vue compacte **1 ligne par bug → clic pour déplier** les détails complets (symptôme en jeu, correctif, fichier technique, gravité).
   - 4 catégories dédiées : **Plateau & Swaps**, **Shop & Économie**, **Vision & Étoiles**, **Équipements & Réseau**.
   - Badges sidebar explicites : pastille **rouge** = bugs *Ouverts*, pastille **ambre** = bugs *À tester* (avec infobulle détaillée).
   - **Live-reload** : le backend Rust surveille `data/bugs_registry.json` toutes les `1,5 s` ; toute mise à jour (manuelle, via le bouton *Signaler un bug*, changement de statut ou `utils/auto_audit.py --sync-bugs`) apparaît instantanément dans l'`.exe` sans recompilation.
6. **Paramètres** : formulaire visuel + éditeur JSON validé (`config/dashboard_config.json`), options d'application (`Lancer réduit`, `Notifications Windows`, `Contraste renforcé`) et changement du mot de passe développeur.

---

## 3. Compilation Windows `.exe`

Le workflow GitHub Actions [`.github/workflows/build-tauri-exe.yml`](../.github/workflows/build-tauri-exe.yml) compile automatiquement :
- `merge-tactics-dashboard.exe` (exécutable portable)
- l'installeur Windows NSIS (`bundle/nsis/*.exe`)

Déclenchement manuel (`workflow_dispatch`) ou automatique sur tag Git `v*`.

---

> **Avis légal (Supercell Fan Content Policy)** : Ce matériel n'est pas officiel et n'est pas approuvé par Supercell. Pour plus d'informations, consultez la [Politique de contenu des fans de Supercell](https://supercell.com/en/fan-content-policy/). L'automatisation de parties en ligne peut enfreindre les Conditions d'Utilisation ; privilégiez le **Labo Combat 2D hors-ligne**, le simulateur et le mode lecture seule `--observe`.
