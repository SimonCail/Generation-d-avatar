import imageio.v3 as iio
import os
import src.user_consts as consts
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage

import base64
import io
import uuid


def dream_scene_txt_two_image(prompt, style):
    """
    Génère 4 images (une par une), les sauvegarde localement et les retourne
    sous forme de liste base64.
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

    # --- 3. Configuration de la génération (version sûre) ---
    lcm_diffusion_setting.prompt = full_prompt

    base64_images_list = []
    num_images_to_generate = 4  # On génère 4 images

    print(f"Génération de {num_images_to_generate} images (une par une) pour : {full_prompt}")

    # --- DÉBUT DE LA MODIFICATION : Boucle de génération ---
    for i in range(num_images_to_generate):
        print(f"Génération image {i + 1}/{num_images_to_generate}...")

        # On appelle la fonction de génération originale, 1 fois
        result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
        image = result[0]  # L'image est un array numpy

        # --- Sauvegarde locale et Conversion Base64 ---
        try:
            output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
            os.makedirs(output_dir, exist_ok=True)
            filename = f"{uuid.uuid4()}.png"
            out_fpath = os.path.join(output_dir, filename)
            iio.imwrite(out_fpath, image)  # Sauvegarde locale

            # --- Conversion en Base64 ---
            buffer = io.BytesIO()
            iio.imwrite(buffer, image, format="PNG")  # Écrit l'image en PNG dans la RAM
            image_bytes = buffer.getvalue()
            image_base64 = base64.b64encode(image_bytes).decode('utf-8')
            base64_images_list.append(image_base64)

        except Exception as e:
            print(f"Erreur lors de la sauvegarde ou de l'encodage de l'image {i + 1} : {e}")
    # --- FIN DE LA MODIFICATION ---

    print(f"{len(base64_images_list)} images prêtes à être retournées.")
    # Retourne la LISTE des strings base64
    return base64_images_list