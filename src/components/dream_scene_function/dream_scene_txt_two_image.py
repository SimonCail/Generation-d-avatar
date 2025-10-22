import imageio.v3 as iio
import os

from PIL import Image

import src.user_consts as consts
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy

import uuid

from src.components.dream_scene_function.utils.cache import (
    make_cache_key, load_from_disk_cache, save_to_disk_cache,
    memory_cache_lookup, image_to_base64
)


def dream_scene_txt_two_image(prompt, style):
    """
    Génère une image, la sauvegarde localement et la retourne en base64.
    """
    print("Initialisation du modèle LCM... (cela peut prendre un moment)")
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()
    print("Modèle initialisé. Prêt à recevoir des requêtes.")

    style_description = consts.STYLES.get(style, style)

    best_prompt = choose_best_strategy(prompt, mode="txt2img")

    # Combinaison du prompt
    full_prompt = f"{best_prompt}, {style_description}"
    print(f"Génération d'image pour le prompt : {full_prompt}")

    # ==== Cache ====
    params = {"style": style_description, "task": "txt2img"}
    key = make_cache_key(full_prompt, params)

    mem_path = memory_cache_lookup(key)
    if mem_path and os.path.exists(mem_path):
        print(" Image trouvée dans le cache mémoire.")
        img = iio.imread(mem_path)
        return image_to_base64(Image.fromarray(img))

    cached_img = load_from_disk_cache(key)
    if cached_img is not None:
        print(" Image trouvée dans le cache disque.")
        memory_cache_lookup.cache_clear()
        memory_cache_lookup(key)
        return image_to_base64(cached_img)

    # Générer l'image
    lcm_diffusion_setting.prompt = full_prompt
    result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
    image = result[0]

    save_to_disk_cache(key, image)
    memory_cache_lookup.cache_clear()
    memory_cache_lookup(key)

    # Sauvegarde locale
    try:
        output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{uuid.uuid4()}.png"
        out_fpath = os.path.join(output_dir, filename)
        iio.imwrite(out_fpath, image)
        print(f"Image sauvegardée ici : {out_fpath}")
    except Exception as e:
        print(f"Erreur lors de la sauvegarde de l'image : {e}")

    # Conversion en base64
    return image_to_base64(image)
