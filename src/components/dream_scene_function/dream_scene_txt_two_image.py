import imageio.v3 as iio  # Importation recommandée (v3)
import os
import src.user_consts as consts
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage

import base64
import io
import uuid  # Pour générer des noms de fichiers uniques




# --- 3. Définition de la fonction de génération ---
# (C'est votre code corrigé, maintenant c'est une fonction "helper")
def dream_scene_txt_two_image(prompt, style):
    """
    Génère une image, la sauvegarde localement et la retourne en base64.
    """
    print("Initialisation du modèle LCM... (cela peut prendre un moment)")
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()
    print("Modèle initialisé. Prêt à recevoir des requêtes.")

    # Combine le prompt et le style
    style_description = consts.STYLES.get(style, style)

    # --- 2. Combinaison du prompt ---
    full_prompt = f"{prompt}, {style_description}"
    print(f"Génération d'image pour le prompt : {full_prompt}")

    # Générer l'image (utilise le 'model' global)
    lcm_diffusion_setting.prompt = full_prompt
    result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
    image = result[0]  # L'image est un array numpy

    # --- Sauvegarde locale (optionnelle mais utile) ---
    try:
        output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{uuid.uuid4()}.png"
        out_fpath = os.path.join(output_dir, filename)
        iio.imwrite(out_fpath, image)  # Utilise imwrite pour image unique
        print(f"Image sauvegardée ici : {out_fpath}")
    except Exception as e:
        print(f"Erreur lors de la sauvegarde de l'image : {e}")

    # --- Conversion en Base64 pour la réponse API (essentiel) ---
    try:
        buffer = io.BytesIO()
        iio.imwrite(buffer, image, format="PNG")  # Écrit l'image en PNG dans la RAM
        image_bytes = buffer.getvalue()
        image_base64 = base64.b64encode(image_bytes).decode('utf-8')
        return image_base64  # Retourne la string base64

    except Exception as e:
        print(f"Erreur lors de l'encodage en base64 : {e}")
        return None
