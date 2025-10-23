from diskcache import Cache
import hashlib
import os
import json

# === Configuration du cache ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))
CACHE_DIR = os.path.join(BASE_DIR, "static", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

cache = Cache(CACHE_DIR)
DEBUG_CACHE = True


def make_key(**kwargs):
    normalized = {}
    for k, v in kwargs.items():
        if v is None or k == "full_prompt":
            continue
        if isinstance(v, float):
            v = round(v, 4)
        elif isinstance(v, (int, bool)):
            v = int(v)
        elif isinstance(v, str):
            v = v.strip().lower()
        elif isinstance(v, dict):
            v = json.dumps(v, sort_keys=True)
        normalized[k] = v

    raw = json.dumps(normalized, sort_keys=True, separators=(",", ":"))
    key = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    print(f"[DISKCACHE] Génération clé stable : {key} | {normalized}")
    return key


# === Gestion IMAGES ===
def save_image_to_cache(image_base64, **kwargs):
    key = make_key(**kwargs)
    cache[key] = image_base64
    if DEBUG_CACHE:
        print(f"[DISKCACHE] Image sauvegardée : {key}")
    return key


def get_cached_image(**kwargs):
    key = make_key(**kwargs)
    value = cache.get(key)
    if value:
        if DEBUG_CACHE:
            print(f"[DISKCACHE] Image trouvée : {key}")
    else:
        if DEBUG_CACHE:
            print(f"[DISKCACHE] Image manquante : {key}")
    return value


# === Gestion VIDÉOS ===
def save_video_to_cache(video_path, **kwargs):
    key = make_key(**kwargs)
    # On stocke le chemin relatif ou absolu
    cache[key] = os.path.normpath(video_path)
    if DEBUG_CACHE:
        print(f"[DISKCACHE] Vidéo sauvegardée : {key} → {video_path}")
    return key


def get_cached_video(**kwargs):
    key = make_key(**kwargs)
    path = cache.get(key)
    if path and os.path.exists(path):
        if DEBUG_CACHE:
            print(f"[DISKCACHE] Vidéo trouvée : {key} → {path}")
        return path
    else:
        if DEBUG_CACHE:
            print(f"[DISKCACHE] Vidéo non trouvée ou manquante : {key}")
        return None
