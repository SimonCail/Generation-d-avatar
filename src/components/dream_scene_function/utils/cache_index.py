import os
import json
import hashlib
import base64
from functools import lru_cache
from threading import Lock

# === Paramètres globaux ===
CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(__file__)))), "static", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
CACHE_FILE = os.path.join(CACHE_DIR, "cache_index.json")
_CACHE_LOCK = Lock()
DEBUG_CACHE = True

# === Fonctions utilitaires ===
def _make_cache_key(**kwargs) -> str:
    clean_kwargs = {}
    for k, v in kwargs.items():
        if k == "full_prompt" or v is None:
            continue
        if isinstance(v, float):
            v = round(v, 4)
        elif isinstance(v, str):
            v = v.strip()
        clean_kwargs[k] = v

    raw = json.dumps(clean_kwargs, sort_keys=True)
    key = hashlib.sha256(raw.encode()).hexdigest()
    if DEBUG_CACHE:
        print(f"[CACHE KEY GEN] {key} | params: {clean_kwargs}")
    return key

def _load_global_cache() -> dict:
    """
    Charge le cache global depuis le disque (ou crée un nouveau dict).
    """
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_global_cache(data: dict):
    """
    Sauvegarde le cache global sur disque.
    """
    with _CACHE_LOCK:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)


# === Interface publique ===
def save_image_to_cache(image_base64: str, **kwargs):
    """
    Sauvegarde une image encodée en base64 dans le cache global.

    Args:
        image_base64:
        **kwargs:

    Returns:
        La clé de cache générée
    """
    cache = _load_global_cache()
    key = _make_cache_key(**kwargs)
    if DEBUG_CACHE:
        print(f"[CACHE SAVE] key={key}")
    cache[key] = {
        "params": kwargs,
        "image_base64": image_base64
    }
    _save_global_cache(cache)
    return key

def load_image_from_cache(**kwargs):
    cache = _load_global_cache()
    key = _make_cache_key(**kwargs)
    if DEBUG_CACHE:
        print(f"Cache load key={key}")
    item = cache.get(key)
    if item:
        print(f"Cache {key}")
    else:
        print(f"No cache {key}")
    return item["image_base64"] if item else None


# === Gestion du cache pour les vidéos ===
def save_video_to_cache(video_path: str, **kwargs):
    """
    Sauvegarde le chemin complet d'une vidéo dans le cache global.
    """
    cache = _load_global_cache()
    key = _make_cache_key(**kwargs)
    if DEBUG_CACHE:
        print(f"[CACHE SAVE VIDEO] key={key} | path={video_path}")

    norm_path = video_path.replace("\\", "/")

    cache[key] = {
        "params": kwargs,
        "video_path": norm_path
    }
    _save_global_cache(cache)
    return key



def get_cached_video(**kwargs):
    """
    Récupère une vidéo mise en cache si elle existe.
    """
    cache = _load_global_cache()
    key = _make_cache_key(**kwargs)
    if DEBUG_CACHE:
        print(f"[CACHE LOAD VIDEO] key={key}")

    item = cache.get(key)
    if not item:
        print(f"[CACHE MISS VIDEO] {key}")
        return None

    video_path = item.get("video_path", "").replace("\\", "/")

    # Vérifie s’il existe réellement
    if os.path.exists(video_path):
        print(f"[CACHE TROUVE VIDEO] {key} → {video_path}")
        return video_path
    else:
        print(f"[CACHE MANQUE VIDEO] {key} → fichier manquant ({video_path})")
        return None

@lru_cache(maxsize=128)
def get_cached_image(**kwargs):
    """
    Combine cache mémoire (rapide) + cache global disque.
    """
    return load_image_from_cache(**kwargs)
