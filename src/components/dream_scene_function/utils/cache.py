import os
import json
import hashlib
from functools import lru_cache
from PIL import Image
import io
import base64

from src.components.dream_scene_function.utils.cache_index import register_cache_entry

# === Répertoires ===
CACHE_DIR = "static/cache"
os.makedirs(CACHE_DIR, exist_ok=True)


def make_cache_key(prompt, params):
    """
    Crée une clé unique à partir du prompt et des paramètres de génération.
    """
    data = {"prompt": prompt, **params}
    raw = json.dumps(data, sort_keys=True)
    return hashlib.sha256(raw.encode()).hexdigest()


def get_cache_path(key):
    """Retourne le chemin du fichier cache (PNG)."""
    return os.path.join(CACHE_DIR, f"{key}.png")


def load_from_disk_cache(key):
    """Charge une image du cache disque si elle existe."""
    path = get_cache_path(key)
    if os.path.exists(path):
        print(f" Image trouvée dans le cache disque : {path}")
        return Image.open(path)
    return None


def save_to_disk_cache(key, image, metadata=None):
    """Sauvegarde une image + ses métadonnées dans le cache."""
    path = get_cache_path(key)
    image.save(path)
    print(f" Image mise en cache : {path}")

    if metadata:
        register_cache_entry(key, {"image_path": path, **metadata})


@lru_cache(maxsize=50)
def memory_cache_lookup(key):
    """
    Vérifie le cache mémoire LRU (les 50 dernières clés).
    """
    path = get_cache_path(key)
    if os.path.exists(path):
        print(f" Image trouvée dans le cache mémoire : {key}")
        return path
    return None


def image_to_base64(image):
    """Convertit une image PIL → base64."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")
