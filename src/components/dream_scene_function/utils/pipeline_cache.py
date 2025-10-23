from functools import lru_cache
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline
from src.components.dream_scene_function.utils import get_promptist_model

# === Fonctions de cache pour les pipelines et modèles ===
@lru_cache(maxsize=1)
def get_cached_lcm_model_pipeline():
    return get_lcm_model_pipeline()

@lru_cache(maxsize=1)
def get_cached_img2img_pipeline():
    return get_image_to_image_pipeline(get_cached_lcm_model_pipeline())

@lru_cache(maxsize=1)
def get_cached_promptist_model():
    return get_promptist_model()
