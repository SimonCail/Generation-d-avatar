import os
import json
from datetime import datetime

CACHE_INDEX_FILE = "static/cache/cache_index.json"
os.makedirs(os.path.dirname(CACHE_INDEX_FILE), exist_ok=True)

# Chargement initial
if os.path.exists(CACHE_INDEX_FILE):
    with open(CACHE_INDEX_FILE, "r", encoding="utf-8") as f:
        CACHE_INDEX = json.load(f)
else:
    CACHE_INDEX = {}

def register_cache_entry(key: str, metadata: dict):
    """Ajoute une entrée dans le fichier d’index."""
    metadata["timestamp"] = datetime.now().isoformat()
    CACHE_INDEX[key] = metadata
    with open(CACHE_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(CACHE_INDEX, f, indent=2, ensure_ascii=False)
    print(f" Cache indexé : {key[:12]} ({metadata.get('task', '')})")

def get_cached_entry(key: str):
    """Récupère les métadonnées d’une clé."""
    return CACHE_INDEX.get(key)
