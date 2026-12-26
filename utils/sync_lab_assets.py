"""
Synchronize official Merge Tactics visual assets and FR/EN metadata from
mergetacticsbuild.com into local offline WebP sprites for the Tauri 2D Lab.

Usage:
    python utils/sync_lab_assets.py
"""

import concurrent.futures
import json
import os
import re
import sys
import urllib.request

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.traits import TROOP_TRAITS
from config.unit_costs import unit_costs
from config.unit_roles import troop_role

BASE_URL = "https://mergetacticsbuild.com"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUBLIC_WIKI_DIR = os.path.join(REPO_ROOT, "dashboard-tauri", "src", "assets", "wiki")
CATALOG_OUT = os.path.join(REPO_ROOT, "dashboard-tauri", "src", "data", "wikiCatalog.json")
TEMPLATES_DIR = os.path.join(REPO_ROOT, "templates")

# Exact mapping between wiki troop keys and internal `sim_fastfight` IDs
WIKI_TO_INTERNAL_TROOP = {
    "knight_mt": "knight",
    "archer_mt": "archer",
    "minipekka_mt": "mini_pekka",
    "royalgiant_mt": "royal_giant",
    "goblin_mt": "goblin",
    "speargoblin_mt": "spear_goblin",
    "bomber_mt": "bomber",
    "barbarian_mt": "barbarian",
    "valkyrie_mt": "valkyrie",
    "pekka_mt": "pekka",
    "giantskeleton_mt": "giant_skeleton",
    "dartgoblin_mt": "dart_goblin",
    "executioner_mt": "executioner",
    "princess_mt": "princess",
    "bandit_mt": "bandit",
    "goblinmachine_mt": "goblin_machine",
    "mega_knight": "mega_knight",
    "royal_ghost": "royal_ghost",
    "skeletonking_mt": "skeleton_king",
    "goldenknight_mt": "golden_knight",
    "archer_queen": "archer_queen",
    "dummy_mt": "trait_dummy",
    "musketeer_mt": "musketeer",
    "witch": "witch",
    "giant_mt": "giant",
    "goblin_demolisher": "goblin_demolisher",
    "bossbandit_mt": "boss_bandit",
    "firecracker_mt": "firecracker",
    "magicarcher_mt": "magic_archer",
    "darkprince_mt": "dark_prince",
    # Retired / past seasons (non-S12, greyed-out & locked in Lab)
    "prince_mt": "prince",
    "skeletondragon_mt": "skeleton_dragons",
    "wizard_mt": "wizard",
    "electro_giant": "electro_giant",
    "baby_dragon": "baby_dragon",
    "electro_wizard": "electro_wizard",
    "monk_mt": "monk",
    "goblincage_mt": "goblin_cage",
    "hogrider_mt": "hog_rider",
    "ramrider_mt": "ram_rider",
}

# French polish overrides for cards where the wiki left English names on /fr
FR_TROOP_OVERRIDES = {
    "firecracker": "Artificière",
    "magic_archer": "Archer magique",
    "goblin_cage": "Cage à gobelins",
    "boss_bandit": "Cheffe voleuse",
    "hog_rider": "Chevaucheur de cochon",
    "ram_rider": "Cavalière bélier",
    "trait_dummy": "Mannequin",
}

# Historical seasons for retired troops (not active in Season 12)
RETIRED_TROOP_META = {
    "prince": {"cost": 3, "role": "front", "seasons": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], "img_cands": ["/images/cards/prince_mt.webp", "/images/troops/Prince_card.png"], "tpl": "units/prince.png"},
    "hog_rider": {"cost": 3, "role": "front", "seasons": [8, 9, 10, 11], "img_cands": ["/images/cards/hogrider_mt.png", "/images/cards/hogrider_mt.webp"], "tpl": "units/hog_rider.png"},
    "ram_rider": {"cost": 4, "role": "front", "seasons": [9, 10, 11], "img_cands": ["/images/cards/ramrider_mt.png", "/images/cards/ramrider_mt.webp"], "tpl": "units/ram_rider.png"},
    "goblin_cage": {"cost": 3, "role": "front", "seasons": [9, 10, 11], "img_cands": ["/images/cards/goblincage_mt.png", "/images/cards/goblincage_mt.webp"], "tpl": "units/goblin_cage.png"},
    "electro_wizard": {"cost": 4, "role": "back", "seasons": [4, 5, 6, 7, 8, 9, 10, 11], "img_cands": ["/images/cards/electro_wizard.webp", "/images/troops/Electro_Wizard_card.png"], "tpl": "units/electro_wizard.png"},
    "baby_dragon": {"cost": 4, "role": "back", "seasons": [3, 4, 5, 6, 7, 8, 9, 10, 11], "img_cands": ["/images/cards/baby_dragon.webp", "/images/troops/Baby_Dragon_card.png"], "tpl": None},
    "electro_giant": {"cost": 4, "role": "front", "seasons": [4, 5, 6, 7, 8, 9, 10], "img_cands": ["/images/cards/electro_giant.webp", "/images/troops/Electro_Giant_card.png"], "tpl": None},
    "wizard": {"cost": 3, "role": "back", "seasons": [2, 3, 4, 5, 6, 7, 8, 9], "img_cands": ["/images/cards/wizard_mt.webp", "/images/troops/Wizard_card.png"], "tpl": None},
    "skeleton_dragons": {"cost": 3, "role": "back", "seasons": [2, 3, 4, 5, 6, 7, 8], "img_cands": ["/images/cards/skeletondragon_mt.webp", "/images/troops/Skeleton_Dragons_card.png"], "tpl": None},
    "monk": {"cost": 5, "role": "front", "seasons": [5, 6, 7, 8, 9, 10], "img_cands": ["/images/cards/monk_mt.webp", "/images/troops/Monk_card.png"], "tpl": None},
}

# Active Season 12 combat equipment (12 items 1:1 with `sim_fastfight/src/data.rs`)
S12_COMBAT_EQUIPMENT_BY_IMG = {
    "pekka_sword.png": ("pekka_sword", "T1", "Épée du P.E.K.K.A"),
    "maidernsshield.png": ("maidens_shield", "T1", "Bouclier de la Demoiselle"),
    "princeslance.png": ("princes_lance", "T1", "Lance du Prince"),
    "fishermanshook.png": ("fishermans_hook", "T1", "Harpon du Pêcheur"),
    "valkyriesaxe.png": ("valkyries_axe", "T1", "Hache de la Valkyrie"),
    "lumberjack_jar.png": ("lumberjacks_jar", "T1", "Rage du Bûcheron"),
    "battle_healer_blessing.png": ("battle_healers_blessing", "T1", "Bénédiction Guérisseuse"),
    "archer_queen_cape.png": ("archer_queens_cape", "T1", "Cape de la Reine Archère"),
    "legendary_shield.png": ("legendary_shield", "T3", "Bouclier Légendaire"),
    "legendary_lance.png": ("legendary_lance", "T3", "Lance Légendaire"),
    "legendary_axe.png": ("legendary_axe", "T3", "Hache Légendaire"),
}

S12_TRAITS = {
    "ace", "assassin", "blaster", "clan", "forest", "goblin",
    "noble", "ranger", "superstar", "tank", "undead", "warrior",
}

FR_TRAIT_OVERRIDES = {
    "ace": "As",
    "assassin": "Assassin",
    "blaster": "Blaster",
    "clan": "Clan",
    "forest": "Forêt",
    "goblin": "Gobelin",
    "noble": "Noble",
    "ranger": "Ranger",
    "superstar": "Superstar",
    "tank": "Tank",
    "undead": "Revenant",
    "warrior": "Guerrier",
}

# Combat-simulatable modifiers in `sim_fastfight` (only these + 'none' are unlocked)
SIMULATABLE_MODIFIER_IMG = {
    "augment_icon_monster_drink.png": ("bebida_monstruosa", "Boisson Monstrueuse", "Monster Drink"),
    "augment_icon_last_survivor.webp": ("ultimo_esfuerzo", "Dernier Survivant", "Last Survivor"),
}

# Economy-only Season 12 modifiers (locked/greyed in 1v1 Combat Lab per user choice)
S12_ECON_MODIFIER_IMGS = {
    "augment_icon_trait_training.png",
    "augment_icon_big_bucks.png",
    "augment_icon_echo_bench.png",
    "augment_icon_pandoras_bench.png",
    "augment_icon_on_the_house.png",
    "augment_icon_mystery_shop.png",
    "augment_icon_trait_gift.png",
    "augment_icon_youre_mine.png",
    "augment_icon_orbs_galore.png",
}

RULER_IMG_MAP = {
    "royale_king": ("Royale King", "Roi Royal", "/images/king_card.png"),
    "spirit_empress": ("Spirit Empress", "Impératrice Spirituelle", "/images/maiden_dragon.webp"),
    "barbarian_king": ("Barbarian King", "Roi Barbare", "/images/barbarianking_mt.png"),
    "elixir_loong": ("Elixir Loong", "Dragon d'Élixir", "/images/loong_card.webp"),
    "goblin_queen": ("Goblin Queen", "Reine des Gobelins", "/images/goblin_queen.png"),
    "dagger_duchess": ("Dagger Duchess", "Duchesse des Dagues", "/images/daggerduchess_card.webp"),
}


def fetch_bytes(url: str, timeout: int = 20) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def fetch_text(url: str) -> str:
    return fetch_bytes(url).decode("utf-8", "replace")


def decode_next_f(html: str) -> str:
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"(.*?)"\]\)', html, re.S)
    out = []
    for c in chunks:
        try:
            out.append(json.loads('"' + c + '"'))
        except Exception:
            pass
    return "".join(out)


def extract_obj_containing(txt: str, needle: str) -> dict:
    idx = txt.find(needle)
    if idx == -1:
        return {}
    depth = 0
    start = idx
    while start > 0:
        if txt[start] == "}":
            depth += 1
        elif txt[start] == "{":
            if depth == 0:
                break
            depth -= 1
        start -= 1
    depth = 0
    end = start
    while end < len(txt):
        if txt[end] == "{":
            depth += 1
        elif txt[end] == "}":
            depth -= 1
            if depth == 0:
                end += 1
                break
        end += 1
    return json.loads(txt[start:end])


def save_webp(raw_bytes: bytes, dest_path: str, max_side: int) -> bool:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return False
    h, w = img.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    if scale < 1.0:
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    ok, enc = cv2.imencode(".webp", img, [int(cv2.IMWRITE_WEBP_QUALITY), 86])
    if not ok:
        return False
    with open(dest_path, "wb") as f:
        f.write(enc.tobytes())
    return True


def download_or_fallback(candidates, dest_path: str, max_side: int, local_tpl: str = None) -> bool:
    if os.path.isfile(dest_path) and os.path.getsize(dest_path) > 100:
        return True
    for rel in candidates:
        if not rel:
            continue
        url = rel if rel.startswith("http") else (BASE_URL + rel)
        try:
            raw = fetch_bytes(url, timeout=15)
            if save_webp(raw, dest_path, max_side):
                return True
        except Exception:
            continue
    if local_tpl:
        full_tpl = os.path.join(TEMPLATES_DIR, local_tpl)
        if os.path.isfile(full_tpl):
            with open(full_tpl, "rb") as f:
                if save_webp(f.read(), dest_path, max_side):
                    return True
    return False


def slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return s or "item"


def main():
    print("[sync] Fetching mergetacticsbuild.com EN & FR wiki pages...")
    en_troops_html = fetch_text(BASE_URL + "/en/wiki/troops")
    fr_troops_html = fetch_text(BASE_URL + "/fr/wiki/troops")
    en_eq_html = fetch_text(BASE_URL + "/en/wiki/equipment")
    fr_eq_html = fetch_text(BASE_URL + "/fr/wiki/equipment")
    en_tr_html = fetch_text(BASE_URL + "/en/wiki/traits?filter=all")
    fr_tr_html = fetch_text(BASE_URL + "/fr/wiki/traits?filter=all")
    en_mod_html = fetch_text(BASE_URL + "/en/wiki/modifiers?filter=all")
    fr_mod_html = fetch_text(BASE_URL + "/fr/wiki/modifiers?filter=all")

    # Find the shared 9091-style data chunk dynamically
    chunk_urls = sorted(set(re.findall(r'/_next/static/chunks/[a-zA-Z0-9_\-\./]+\.js', en_troops_html)))
    data_js = ""
    for c in chunk_urls:
        if any(x in c for x in ("webpack", "framework", "main-", "polyfills", "layout")):
            continue
        txt = fetch_text(BASE_URL + c)
        if "firecracker_mt" in txt and "/images/cards/" in txt:
            data_js = txt
            print(f"[sync] Found card data chunk: {c}")
            break

    # Extract troop image map from JS chunk
    js_troop_imgs = {}
    js_troop_season = {}
    for m in re.finditer(r'\{id:"([^"]+)",name:"([^"]+)",image:"([^"]+)"(.*?)\}(?=,\{id:|])', data_js):
        wk_id, _nm, img_path, rest = m.groups()
        js_troop_imgs[wk_id] = img_path
        sm = re.search(r'season:(\d+)', rest)
        if sm:
            js_troop_season[wk_id] = int(sm.group(1))

    en_troops_dict = extract_obj_containing(decode_next_f(en_troops_html), '"firecracker_mt"')
    fr_troops_dict = extract_obj_containing(decode_next_f(fr_troops_html), '"firecracker_mt"')

    tasks = []

    # 1. TROOPS
    troops_out = []
    for wk_id, internal_id in WIKI_TO_INTERNAL_TROOP.items():
        en_info = en_troops_dict.get(wk_id, {})
        fr_info = fr_troops_dict.get(wk_id, {})
        name_en = en_info.get("name") or internal_id.replace("_", " ").title()
        name_fr = FR_TROOP_OVERRIDES.get(internal_id) or fr_info.get("name") or name_en

        is_s12 = (internal_id in unit_costs) or (internal_id == "trait_dummy")
        if is_s12:
            cost = 0 if internal_id == "trait_dummy" else int(unit_costs[internal_id])
            role = "front" if internal_id == "trait_dummy" else troop_role(internal_id)
            traits = [] if internal_id == "trait_dummy" else list(TROOP_TRAITS.get(internal_id, ()))
            intro_s = js_troop_season.get(wk_id, 12 if internal_id in ("firecracker", "magic_archer", "royal_giant") else 1)
            seasons = list(range(min(intro_s, 12), 13))
            cands = [js_troop_imgs.get(wk_id)]
            local_tpl = "rewards/trait_dummy.png" if internal_id == "trait_dummy" else f"units/{internal_id}.png"
        else:
            rm = RETIRED_TROOP_META[internal_id]
            cost = rm["cost"]
            role = rm["role"]
            traits = []
            seasons = rm["seasons"]
            cands = rm["img_cands"]
            local_tpl = rm["tpl"]

        dest_rel = f"/wiki/cards/{internal_id}.webp"
        dest_abs = os.path.join(PUBLIC_WIKI_DIR, "cards", f"{internal_id}.webp")
        tasks.append((internal_id, cands, dest_abs, 144, local_tpl))
        troops_out.append({
            "id": internal_id,
            "name_en": name_en,
            "name_fr": name_fr,
            "short": internal_id[:3].upper(),
            "cost": cost,
            "role": role,
            "traits": traits,
            "image": dest_rel,
            "seasons": seasons,
            "availableInS12": is_s12,
            "simulatable": is_s12,
        })

    # 2. EQUIPMENT
    en_eq_txt = decode_next_f(en_eq_html)
    fr_eq_txt = decode_next_f(fr_eq_html)
    en_eq_pairs = re.findall(r'\{"src":"(/images/(?:modifiers|icons)/[^"]+)","alt":"([^"]+)"', en_eq_txt)
    fr_eq_pairs = re.findall(r'\{"src":"(/images/(?:modifiers|icons)/[^"]+)","alt":"([^"]+)"', fr_eq_txt)
    eq_en_map = {}
    for s, a in en_eq_pairs:
        eq_en_map.setdefault(s, re.sub(r"^Equipment:\s*", "", a).strip())
    eq_fr_map = {}
    for s, a in fr_eq_pairs:
        eq_fr_map.setdefault(s, re.sub(r"^Équipement\s*:\s*", "", a).strip())

    equipment_out = []
    seen_eq_ids = set()
    for src_path, name_en in eq_en_map.items():
        fname = os.path.basename(src_path)
        if fname in S12_COMBAT_EQUIPMENT_BY_IMG:
            eq_id, tier, fr_override = S12_COMBAT_EQUIPMENT_BY_IMG[fname]
            name_fr = fr_override
            seasons = [11, 12] if tier == "T3" else [9, 10, 11, 12]
            avail_s12 = True
            simulatable = True
            category = "combat"
        else:
            eq_id = slugify(name_en)
            name_fr = eq_fr_map.get(src_path, name_en)
            is_emblem = "/images/icons/" in src_path or any(
                w in fname for w in ("horn", "flute", "lute", "trumpet", "drum")
            )
            is_retired_emblem = any(w in fname for w in ("rider", "boss"))
            if is_emblem and not is_retired_emblem:
                tier = "T2"
                seasons = [11, 12]
                avail_s12 = True
                simulatable = False
                category = "emblem"
            else:
                tier = "T1"
                seasons = [9, 10]
                avail_s12 = False
                simulatable = False
                category = "retired"

        if eq_id in seen_eq_ids:
            continue
        seen_eq_ids.add(eq_id)
        dest_rel = f"/wiki/equipment/{eq_id}.webp"
        dest_abs = os.path.join(PUBLIC_WIKI_DIR, "equipment", f"{eq_id}.webp")
        tasks.append((eq_id, [src_path], dest_abs, 96, None))
        equipment_out.append({
            "id": eq_id,
            "name_en": name_en,
            "name_fr": name_fr,
            "tier": tier,
            "category": category,
            "image": dest_rel,
            "seasons": seasons,
            "availableInS12": avail_s12,
            "simulatable": simulatable,
        })

    # Always include Season 12 Legendary Duchess' Dagger (local template fallback if missing on wiki)
    if "duchess_dagger" not in seen_eq_ids:
        dest_rel = "/wiki/equipment/duchess_dagger.webp"
        dest_abs = os.path.join(PUBLIC_WIKI_DIR, "equipment", "duchess_dagger.webp")
        tasks.append((
            "duchess_dagger",
            ["/images/modifiers/duchess_dagger.png", "/images/modifiers/legendary_dagger.png"],
            dest_abs,
            96,
            "rewards/legendary_equipment_dagger.png",
        ))
        equipment_out.append({
            "id": "duchess_dagger",
            "name_en": "Duchess' Dagger",
            "name_fr": "Dague de la Duchesse",
            "tier": "T3",
            "category": "combat",
            "image": dest_rel,
            "seasons": [12],
            "availableInS12": True,
            "simulatable": True,
        })

    # Sort equipment: simulatable T1/T3 first, then locked
    equipment_out.sort(key=lambda x: (0 if x["simulatable"] else 1, 0 if x["tier"] == "T1" else 1, x["name_fr"]))

    # 3. TRAITS (SYNERGIES)
    en_tr_txt = decode_next_f(en_tr_html)
    fr_tr_txt = decode_next_f(fr_tr_html)
    en_tr_pairs = re.findall(r'\{"src":"(/images/icons/[^"]+)","alt":"([^"]+)"', en_tr_txt)
    fr_tr_pairs = re.findall(r'\{"src":"(/images/icons/[^"]+)","alt":"([^"]+)"', fr_tr_txt)
    tr_en_map = {}
    for s, a in en_tr_pairs:
        tr_en_map.setdefault(s, a.strip())
    tr_fr_map = {}
    for s, a in fr_tr_pairs:
        tr_fr_map.setdefault(s, a.strip())

    traits_out = []
    for src_path, name_en in tr_en_map.items():
        stem = os.path.splitext(os.path.basename(src_path))[0].lower()
        if stem == "default":
            continue
        is_s12 = stem in S12_TRAITS
        name_fr = FR_TRAIT_OVERRIDES.get(stem) or tr_fr_map.get(src_path, name_en)
        seasons = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] if is_s12 else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
        dest_rel = f"/wiki/traits/{stem}.webp"
        dest_abs = os.path.join(PUBLIC_WIKI_DIR, "traits", f"{stem}.webp")
        tasks.append((stem, [src_path], dest_abs, 72, None))
        traits_out.append({
            "id": stem,
            "name_en": name_en,
            "name_fr": name_fr,
            "image": dest_rel,
            "seasons": seasons,
            "availableInS12": is_s12,
            "simulatable": is_s12,
        })
    traits_out.sort(key=lambda x: (0 if x["availableInS12"] else 1, x["name_fr"]))

    # 4. MODIFIERS
    en_mod_txt = decode_next_f(en_mod_html)
    fr_mod_txt = decode_next_f(fr_mod_html)
    en_mod_pairs = re.findall(r'\{"src":"(/images/modifiers/[^"]+)","alt":"([^"]+)"', en_mod_txt)
    fr_mod_pairs = re.findall(r'\{"src":"(/images/modifiers/[^"]+)","alt":"([^"]+)"', fr_mod_txt)
    mod_en_map = {}
    for s, a in en_mod_pairs:
        mod_en_map.setdefault(s, a.strip())
    mod_fr_map = {}
    for s, a in fr_mod_pairs:
        mod_fr_map.setdefault(s, a.strip())

    modifiers_out = [
        {
            "id": "none",
            "name_en": "No Modifier",
            "name_fr": "Aucun modificateur",
            "image": None,
            "seasons": list(range(1, 13)),
            "availableInS12": True,
            "simulatable": True,
            "reason_locked": None,
        }
    ]
    seen_mod_ids = {"none"}
    for src_path, name_en in mod_en_map.items():
        fname = os.path.basename(src_path)
        if fname in SIMULATABLE_MODIFIER_IMG:
            mod_id, name_fr, _en = SIMULATABLE_MODIFIER_IMG[fname]
            avail_s12 = True
            simulatable = True
            seasons = [11, 12]
            reason = None
        else:
            mod_id = slugify(name_en)
            name_fr = mod_fr_map.get(src_path, name_en)
            avail_s12 = fname in S12_ECON_MODIFIER_IMGS
            simulatable = False
            seasons = [12] if avail_s12 else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            reason = "Économie / draft (sans effet combat 1v1)" if avail_s12 else "Hors Saison 12"
        if mod_id in seen_mod_ids:
            continue
        seen_mod_ids.add(mod_id)
        dest_rel = f"/wiki/modifiers/{mod_id}.webp"
        dest_abs = os.path.join(PUBLIC_WIKI_DIR, "modifiers", f"{mod_id}.webp")
        tasks.append((mod_id, [src_path], dest_abs, 84, None))
        modifiers_out.append({
            "id": mod_id,
            "name_en": name_en,
            "name_fr": name_fr,
            "image": dest_rel,
            "seasons": seasons,
            "availableInS12": avail_s12,
            "simulatable": simulatable,
            "reason_locked": reason,
        })

    # Ensure both simulatable combat modifiers exist even if wiki changes image filename
    for req_id, req_en, req_fr, tpl_rel in [
        ("bebida_monstruosa", "Monster Drink", "Boisson Monstrueuse", "modifiers/bebida_monstruosa.png"),
        ("ultimo_esfuerzo", "Last Survivor", "Dernier Survivant", "modifiers/ultimo_esfuerzo.png"),
    ]:
        if req_id not in seen_mod_ids:
            dest_rel = f"/wiki/modifiers/{req_id}.webp"
            dest_abs = os.path.join(PUBLIC_WIKI_DIR, "modifiers", f"{req_id}.webp")
            tasks.append((req_id, [], dest_abs, 84, tpl_rel))
            modifiers_out.append({
                "id": req_id,
                "name_en": req_en,
                "name_fr": req_fr,
                "image": dest_rel,
                "seasons": [12],
                "availableInS12": True,
                "simulatable": True,
                "reason_locked": None,
            })

    modifiers_out.sort(key=lambda x: (0 if x["id"] == "none" else (1 if x["simulatable"] else (2 if x["availableInS12"] else 3)), x["name_fr"]))

    # 5. RULERS
    rulers_out = []
    for rid, (name_en, name_fr, src_path) in RULER_IMG_MAP.items():
        dest_rel = f"/wiki/rulers/{rid}.webp"
        dest_abs = os.path.join(PUBLIC_WIKI_DIR, "rulers", f"{rid}.webp")
        tasks.append((rid, [src_path], dest_abs, 112, None))
        rulers_out.append({
            "id": rid,
            "name_en": name_en,
            "name_fr": name_fr,
            "image": dest_rel,
        })

    print(f"[sync] Downloading & converting {len(tasks)} WebP sprites in parallel...")
    failed = set()

    def _run_one(item):
        ident, cands, dest_abs, max_side, tpl = item
        ok = download_or_fallback(cands, dest_abs, max_side, tpl)
        return ident, dest_abs, ok

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for ident, dest_abs, ok in ex.map(_run_one, tasks):
            if not ok:
                failed.add(ident)
                print(f"  [WARN] Missing image for: {ident}")

    # Filter out any retired item whose image could not be downloaded (never leave broken img!)
    troops_out = [t for t in troops_out if t["id"] not in failed]
    equipment_out = [e for e in equipment_out if e["id"] not in failed]
    traits_out = [tr for tr in traits_out if tr["id"] not in failed]
    modifiers_out = [m for m in modifiers_out if m["id"] not in failed]
    rulers_out = [r for r in rulers_out if r["id"] not in failed]

    # Sort troops: S12 active by cost & name first, then retired by cost & name
    troops_out.sort(key=lambda x: (0 if x["availableInS12"] else 1, 99 if x["cost"] == 0 else x["cost"], x["name_fr"]))

    catalog = {
        "currentSeason": 12,
        "seasons": list(range(12, 0, -1)),
        "source": BASE_URL,
        "troops": troops_out,
        "equipment": equipment_out,
        "traits": traits_out,
        "modifiers": modifiers_out,
        "rulers": rulers_out,
    }
    os.makedirs(os.path.dirname(CATALOG_OUT), exist_ok=True)
    with open(CATALOG_OUT, "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)

    # Measure total disk size
    total_bytes = 0
    file_count = 0
    for root, _dirs, files in os.walk(PUBLIC_WIKI_DIR):
        for fn in files:
            total_bytes += os.path.getsize(os.path.join(root, fn))
            file_count += 1

    print(
        f"[sync] DONE -> {CATALOG_OUT}\n"
        f"  Troops: {len(troops_out)} ({sum(t['simulatable'] for t in troops_out)} S12 active)\n"
        f"  Equipment: {len(equipment_out)} ({sum(e['simulatable'] for e in equipment_out)} S12 active)\n"
        f"  Traits: {len(traits_out)} ({sum(t['availableInS12'] for t in traits_out)} S12 active)\n"
        f"  Modifiers: {len(modifiers_out)} ({sum(m['simulatable'] for m in modifiers_out)} combat active)\n"
        f"  Rulers: {len(rulers_out)}\n"
        f"  Sprites: {file_count} WebP files ({total_bytes / 1024:.1f} KB total)"
    )


if __name__ == "__main__":
    main()
