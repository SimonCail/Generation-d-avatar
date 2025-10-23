import hashlib

import imageio.v3 as iio
import os
import src.user_consts as consts
import base64
import io
import uuid
from PIL import Image

from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
from src.components.dream_scene_function.utils import get_cached_img2img_pipeline, image_to_base64
from src.components.dream_scene_function.utils.cache_index import get_cached_image, save_image_to_cache

TARGET_SIZE = (512, 512)

def dream_scene_img_two_image(prompt, style_key, image_base64, num_inference_steps=4, guidance_scale=1.0, mode="img2img"):
    """
    Génère une image avec pipeline img2img, à partir d'un prompt, d'un style et d'une image d'entrée (base64),
    et utilise le cache global pour éviter les régénérations inutiles.
    """

    # On prépare les paramètres de cache
    params = {
        "prompt": prompt,
        "style_key": style_key,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "mode": mode,
        "input_image_hash": hashlib.sha256(image_base64.encode()).hexdigest(),
    }

    # On vérifie d'abord le cache global
    cached = get_cached_image(**params)
    if cached:
        print(" Image trouvée dans le cache global (img2img).")
        return cached

    print(" Génération d'une nouvelle image (non trouvée dans le cache)...")

    # Chargement du pipeline
    pipeline_img2img = get_cached_img2img_pipeline()

    # Décodage de l'image base64
    try:
        image_bytes = base64.b64decode(image_base64)
        buffer = io.BytesIO(image_bytes)
        input_image = Image.open(buffer).convert("RGB")
    except Exception as e:
        print(f"Erreur lors du décodage de l'image base64 d'entrée : {e}")
        return None

    # On redimensionne l'image si nécessaire
    try:
        if input_image.size != TARGET_SIZE:
            print(f"Redimensionnement de l'image d'entrée de {input_image.size} à {TARGET_SIZE}")
            input_image = input_image.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    except Exception as e:
        print(f"Erreur lors du redimensionnement de l'image : {e}")
        return None

    # Construction du prompt
    style_description = consts.STYLES.get(style_key, style_key)
    improved_prompt = choose_best_strategy(prompt, mode=mode)
    full_prompt = f"{improved_prompt}, {style_description}"
    print(f"Génération Img2Img pour le prompt : {full_prompt}")

    # Génération de l'image
    try:
        result = pipeline_img2img(
            image=input_image,
            prompt=full_prompt,
            negative_prompt="bad anatomy, deformed, ugly, disfigured",
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
        )
        generated_image = result.images[0]
    except Exception as e:
        print(f"Erreur lors de la génération de l'image : {e}")
        return None

    # Sauvegarde locale
    try:
        output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{uuid.uuid4()}.png"
        out_fpath = os.path.join(output_dir, filename)
        iio.imwrite(out_fpath, generated_image)
        print(f"Image sauvegardée ici : {out_fpath}")
    except Exception as e:
        print(f"Erreur lors de la sauvegarde de l'image : {e}")

    # Conversion en base64
    try:
        image_base64_output = image_to_base64(generated_image)
    except Exception as e:
        print(f"Erreur lors de l'encodage en base64 : {e}")
        return None

    # Enregistre dans le cache global
    save_image_to_cache(image_base64_output, **params)
    print(" Image sauvegardée dans le cache global (img2img).")

    return image_base64_output
