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

# === Génération d'une clé stable pour le cache ===
def make_key(**kwargs):
    """
    Génère une clé de cache stable basée sur les paramètres fournis.
    Args:
        **kwargs:

    Returns:
        str: Clé de cache unique.
    """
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
    """
    Sauvegarde une image encodée en base64 dans le cache avec une clé basée sur les paramètres.
    Args:
        image_base64:
        **kwargs:

    Returns:
        str: Clé de cache utilisée pour sauvegarder l'image.
    """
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
    """
    Sauvegarde le chemin d'une vidéo dans le cache avec une clé basée sur les paramètres.
    Args:
        video_path:
        **kwargs:

    Returns:
        str: Clé de cache utilisée pour sauvegarder la vidéo.
    """
    key = make_key(**kwargs)
    # On stocke le chemin relatif ou absolu (dépend de l'usage)
    cache[key] = os.path.normpath(video_path)
    if DEBUG_CACHE:
        print(f"[DISKCACHE] Vidéo sauvegardée : {key} → {video_path}")
    return key

# === Récupération VIDÉOS ===
def get_cached_video(**kwargs):
    """
    Récupère le chemin d'une vidéo depuis le cache basé sur les paramètres.
    Args:
        **kwargs:

    Returns:
        str or None: Chemin de la vidéo si trouvée, sinon None.
    """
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
