from src.components.dream_scene_function.utils.cache_index import (
    get_cached_image, save_image_to_cache
)
from src.components.dream_scene_function.utils import image_to_base64
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
import src.user_consts as consts


def dream_scene_txt_two_image(prompt, style, seed=42, num_inference_steps=4, guidance_scale=1.0, mode="txt2img"):
    """
    Génère une image avec pipeline txt2img, à partir d'un prompt et d'un style,

    Args:
        prompt:
        style:
        seed:
        num_inference_steps:
        guidance_scale:
        mode:

    Returns:
        image_base64: L'image générée encodée en base64.
    """
    params = {k: v for k, v in {
        "prompt": prompt,
        "style": style,
        "seed": seed,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "mode": mode,
        "full_prompt": None,
    }.items() if v is not None}

    # Vérifie d'abord le cache global
    cached = get_cached_image(**params)
    if cached:
        print("Image trouvée dans le cache global.")
        return cached

    # Sinon, on génère l'image
    print("Génération d'une nouvelle image (non trouvée dans le cache)...")

    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()

    style_description = consts.STYLES.get(style, style)
    best_prompt = choose_best_strategy(prompt, mode=mode)
    full_prompt = f"{best_prompt}, {style_description}"

    params["full_prompt"] = full_prompt

    print("Génération Txt2Img pour le prompt : ", full_prompt)

    lcm_diffusion_setting.prompt = full_prompt

    result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
    image = result[0]

    image_base64 = image_to_base64(image)

    # Enregistre dans le cache global
    save_image_to_cache(image_base64, **params)
    print("Image sauvegardée dans le cache global.")

    return image_base64
