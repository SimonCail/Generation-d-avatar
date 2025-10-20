# components/dream_scene_function/dream_scene_img_two_image.py

import imageio.v3 as iio
import os
import src.user_consts as consts  # S'assurer que consts.STYLES et consts.OUT_IMAGES... y sont
import base64
import io
import uuid
from PIL import Image  # Nécessaire pour décoder l'image pour la pipeline

from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.pipelines.lcm import get_image_to_image_pipeline


# --- PAS D'INITIALISATION DE MODÈLE ICI ---

# La fonction accepte le pipeline pré-chargé et l'image en base64
def dream_scene_img_two_image(img_to_img_pipeline, prompt, style_key, image_base64):
    """
    Génère une image en utilisant un pipeline img2img, à partir d'un prompt,
    d'un style et d'une image d'entrée en base64.
    """

    # --- 1. Décoder l'image d'entrée (envoyée par le JS) ---
    try:
        image_bytes = base64.b64decode(image_base64)
        buffer = io.BytesIO(image_bytes)
        input_image = Image.open(buffer).convert("RGB")  # Ouvrir l'image et s'assurer qu'elle est en RGB
    except Exception as e:
        print(f"Erreur lors du décodage de l'image base64 d'entrée : {e}")
        return None

    # --- 2. Récupérer le style (comme avant) ---
    style_description = consts.STYLES.get(style_key, style_key)
    full_prompt = f"{prompt}, {style_description}"
    print(f"Génération Img2Img pour le prompt : {full_prompt}")

    # --- 3. Génération (utilise le pipeline fourni) ---
    # Note : Le code que vous avez fourni générait une NOUVELLE image
    # au lieu d'UTILISER l'image d'entrée. Ceci est corrigé.
    result = img_to_img_pipeline(
        image=input_image,  # <-- Utilise l'image décodée
        prompt=full_prompt,
        negative_prompt="bad anatomy, deformed, ugly, disfigured",
        num_inference_steps=4,
        guidance_scale=1,
    )
    generated_image = result.images[0]  # L'image de sortie est une PIL.Image

    # --- 4. Sauvegarde locale (optionnelle) ---
    try:
        output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{uuid.uuid4()}.png"
        out_fpath = os.path.join(output_dir, filename)
        # iio peut sauvegarder une PIL.Image
        iio.imwrite(out_fpath, generated_image)
        print(f"Image sauvegardée ici : {out_fpath}")
    except Exception as e:
        print(f"Erreur lors de la sauvegarde de l'image : {e}")

    # --- 5. Conversion en Base64 pour la réponse API (essentiel) ---
    try:
        buffer = io.BytesIO()
        # Écrit la PIL.Image dans la RAM au format PNG
        generated_image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        image_base64_output = base64.b64encode(image_bytes).decode('utf-8')
        return image_base64_output  # Retourne la string base64

    except Exception as e:
        print(f"Erreur lors de l'encodage en base64 : {e}")
        return None