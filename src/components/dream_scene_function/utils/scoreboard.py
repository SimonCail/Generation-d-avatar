import base64
import io
import os
import random

import torch
from PIL import Image

try:
    import clip
    from simulacra_fit_linear_model import AestheticMeanPredictionLinearModel

    SCORING_MODELS_AVAILABLE = True
except ImportError as e:
    print(f"--- ATTENTION : Import manquant pour le scoring ({e}). ---")
    print("--- ATTENTION : Le CLASSEMENT SIMULÉ (PLACEHOLDER) sera utilisé. ---")
    SCORING_MODELS_AVAILABLE = False

import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF
MODEL_AESTHETIC_PATH = "models/sac_public_2022_06_29_vit_b_16_linear.pth"
current_progress = 0

def make_callback(total_steps, progress_start=0, progress_end=100):
    """
    Crée une fonction de callback pour suivre la progression.
    Args:
        total_steps:
        progress_start:
        progress_end:

    Returns:
        callback function
    """
    def callback(step, timestep, latents):
        global current_progress
        percentage = (step / total_steps)
        current_progress = int(progress_start + (progress_end - progress_start) * percentage)
        print(f"Progrès Callback: {current_progress}% (Étape {step}/{total_steps})")

    return callback

def load_scoring_models():
    """
    Charge les modèles de scoring esthétique (CLIP + modèle linéaire).
    Returns:
        tuple: (clip_model, aesthetic_model, normalize, device) ou (None, None, None, None) en cas d'erreur.
    """
    import importlib
    try:
        clip = importlib.import_module("clip")
        simulacra = importlib.import_module("simulacra_fit_linear_model")
        AestheticMeanPredictionLinearModel = getattr(simulacra, "AestheticMeanPredictionLinearModel")
    except Exception as e:
        print(f"--- ATTENTION : Import manquant pour le scoring ({e}). ---")
        print("--- ATTENTION : Le CLASSEMENT SIMULÉ (PLACEHOLDER) sera utilisé. ---")
        return None, None, None, None

    import src.main as main
    pipeline_cache = main.pipeline_cache

    if 'clip_model' in pipeline_cache:
        return (
            pipeline_cache['clip_model'],
            pipeline_cache['aesthetic_model'],
            pipeline_cache['normalize'],
            pipeline_cache['device']
        )

    try:
        print("Chargement des modèles de scoring (une seule fois)...")
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        clip_model_name = 'ViT-B/16'
        clip_model, _ = clip.load(clip_model_name, jit=False, device=device)
        clip_model.eval().requires_grad_(False)
        normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                         std=[0.26862954, 0.26130258, 0.27577711])
        aesthetic_model = AestheticMeanPredictionLinearModel(512)
        if not os.path.exists(MODEL_AESTHETIC_PATH):
            print(f"--- ERREUR: Fichier modèle {MODEL_AESTHETIC_PATH} non trouvé! ---")
            raise FileNotFoundError(f"Missing scoring model file: {MODEL_AESTHETIC_PATH}")
        aesthetic_model.load_state_dict(torch.load(MODEL_AESTHETIC_PATH, map_location=device))
        aesthetic_model = aesthetic_model.to(device)
        main.pipeline_cache['clip_model'] = clip_model
        main.pipeline_cache['aesthetic_model'] = aesthetic_model
        main.pipeline_cache['normalize'] = normalize
        main.pipeline_cache['device'] = device
        print(f"Modèles de scoring chargés sur {device}.")
        return clip_model, aesthetic_model, normalize, device
    except Exception as e:
        print(f"Erreur lors du chargement des modèles de scoring : {e}")
        return None, None, None, None


def get_aesthetic_score(pil_image, clip_model, aesthetic_model, normalize, device):
    """
    Calcule le score esthétique d'une image PIL donnée.

    Args:
        pil_image:
        clip_model:
        aesthetic_model:
        normalize:
        device:

    Returns:
        float: score esthétique
    """
    try:
        img = pil_image.convert('RGB')
        img = TF.resize(img, 224, transforms.InterpolationMode.LANCZOS)
        img = TF.center_crop(img, (224, 224))
        img = TF.to_tensor(img).to(device)
        img = normalize(img)
        img_batch = img[None, ...]
        with torch.no_grad():
            clip_image_embed = F.normalize(
                clip_model.encode_image(img_batch).float(),
                dim=-1
            )
            score = aesthetic_model(clip_image_embed)
        return score.item()
    except Exception as e:
        print(f"Erreur pendant le scoring d'une image: {e}")
        return 0.0

def _run_simulated_classification(base64_images_list):
    """
    Classement simulé des images en utilisant des scores aléatoires.
    Args:
        base64_images_list:

    Returns:
        list: Liste des tuples (image_base64, score)
    """
    print("--- ATTENTION : Utilisation du CLASSEMENT SIMULÉ (Fallback) ---")
    scored_images = []
    for img_b64 in base64_images_list:
        score = random.uniform(0.1, 1.0)
        scored_images.append((img_b64, score))
    scored_images.sort(key=lambda x: x[1], reverse=True)
    if scored_images:
        print(f"Classement (simulé) terminé. Meilleur score: {scored_images[0][1]:.2f}")
    return scored_images

def classify_and_sort_images(base64_images_list):
    """
    Classe et trie les images encodées en base64 selon leur score esthétique.
    Args:
        base64_images_list:

    Returns:
        list: Liste des tuples (image_base64, score) triée par score décroissant.
    """
    clip_model, aesthetic_model, normalize, device = load_scoring_models()
    if not all([clip_model, aesthetic_model, normalize, device]):
        return _run_simulated_classification(base64_images_list)
    print(f"--- Classement réel (Aesthetic Model) de {len(base64_images_list)} images... ---")
    scored_images = []
    for img_b64 in base64_images_list:
        try:
            image_bytes = base64.b64decode(img_b64)
            pil_image = Image.open(io.BytesIO(image_bytes))
            score = get_aesthetic_score(pil_image, clip_model, aesthetic_model, normalize, device)
            scored_images.append((img_b64, score))
        except Exception as e:
            print(f"Erreur décodage/scoring image: {e}. Score de 0 attribué.")
            scored_images.append((img_b64, 0.0))
    scored_images.sort(key=lambda x: x[1], reverse=True)
    if scored_images:
        print(f"Classement (réel) terminé. Meilleur score: {scored_images[0][1]:.4f}")
    else:
        print("Classement (réel) terminé. Aucune image à classer.")
    return scored_images
