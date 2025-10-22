import imageio.v3 as iio
import os
import uuid
from PIL import Image
import src.user_consts as consts

from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy

from src.components.dream_scene_function.utils.cache import (
    make_cache_key, load_from_disk_cache, save_to_disk_cache,
    memory_cache_lookup, image_to_base64
)
from src.components.dream_scene_function.utils.save_metadata import save_generation_metadata


def dream_scene_txt_two_image(prompt, style, seed=42, num_inference_steps=4, guidance_scale=1.0):
    """
    Génère une image (txt2img) avec gestion complète du cache + métadonnées.
    """
    print(" Initialisation du modèle LCM...")
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()

    style_description = consts.STYLES.get(style, style)
    best_prompt = choose_best_strategy(prompt, mode="txt2img")

    full_prompt = f"{best_prompt}, {style_description}"
    print(f" Prompt final : {full_prompt}")

    # === 1. Clé unique basée sur tous les paramètres ===
    params = {
        "prompt": full_prompt,
        "guidance_scale": guidance_scale,
        "num_inference_steps": num_inference_steps,
        "seed": seed,
        "style": style,
        "task": "txt2img"
    }
    key = make_cache_key(full_prompt, params)

    # === 2. Vérifie cache mémoire ===
    mem_path = memory_cache_lookup(key)
    if mem_path and os.path.exists(mem_path):
        print(f" Image trouvée dans le cache mémoire : {key[:12]}")
        img = iio.imread(mem_path)
        return image_to_base64(Image.fromarray(img))

    # === 3. Vérifie cache disque ===
    cached_img = load_from_disk_cache(key)
    if cached_img:
        print(f" Image trouvée dans le cache disque : {key[:12]}")
        return image_to_base64(cached_img)

    # === 4. Génération de l'image ===
    lcm_diffusion_setting.prompt = full_prompt
    result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
    image = result[0]

    # === 5. Sauvegarde dans le cache (avec métadonnées complètes) ===
    save_to_disk_cache(key, image, metadata=params)
    memory_cache_lookup.cache_clear()
    memory_cache_lookup(key)

    # === 6. Sauvegarde locale (copie officielle) ===
    output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{uuid.uuid4()}.png"
    out_fpath = os.path.join(output_dir, filename)
    iio.imwrite(out_fpath, image)
    print(f" Image sauvegardée : {out_fpath}")

    # === 7. Sauvegarde des métadonnées ===
    save_generation_metadata(
        output_path=out_fpath,
        prompt=full_prompt,
        mode="txt2img",
        seed=seed,
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        style=style,
        extra={"cache_key": key}
    )

    return image_to_base64(image)
