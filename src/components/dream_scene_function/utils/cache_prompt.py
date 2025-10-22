import os
import json
import hashlib
from functools import lru_cache

CACHE_FILE = "static/cache/prompt_cache.json"
os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)

# On charge le cache existant au démarrage
if os.path.exists(CACHE_FILE):
    with open(CACHE_FILE, "r", encoding="utf-8") as f:
        PROMPT_CACHE = json.load(f)
else:
    PROMPT_CACHE = {}


def make_key(prompt: str) -> str:
    """Crée une clé unique basée sur le prompt."""
    return hashlib.sha256(prompt.strip().lower().encode()).hexdigest()


def load_prompt_from_cache(prompt: str):
    """Vérifie si un prompt est déjà en cache disque."""
    key = make_key(prompt)
    return PROMPT_CACHE.get(key)


def save_prompt_to_cache(prompt: str, enhanced: str):
    """Sauvegarde un prompt amélioré sur disque."""
    key = make_key(prompt)
    PROMPT_CACHE[key] = enhanced
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(PROMPT_CACHE, f, ensure_ascii=False, indent=2)
    print(f" Prompt mis en cache : {prompt[:40]}... → {enhanced[:40]}...")


@lru_cache(maxsize=300)
def memory_cache_lookup(prompt: str):
    """Cache mémoire rapide (les 300 derniers prompts)."""
    key = make_key(prompt)
    return PROMPT_CACHE.get(key)
