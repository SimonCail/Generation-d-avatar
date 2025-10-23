import io
import base64
import hashlib
from PIL import Image
from diffusers import StableDiffusionInpaintPipeline
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.components.dream_scene_function.utils.cache_index import get_cached_image, save_image_to_cache
from src.components.dream_scene_function.utils import image_to_base64
from src.components.dream_scene_function.utils.compute_mask import compute_mask_hash
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
import src.user_consts as consts

import PIL

from PIL import Image


def generate_inpainted_image(prompt, style_key, image_base, mask_base, num_inference_steps=4, guidance_scale=1.0,
                             mode="inpaint"):
    """
    Generates an inpainted image based on the initial image, mask, and style.

    Args:
        prompt (str): The textual prompt to guide the inpainting.
        init_image (PIL.Image): The initial image to inpaint.
        mask_image (PIL.Image): The binary mask indicating regions to inpaint.
        style (str): The style to apply during inpainting.

    Returns:
        PIL.Image: The resulting inpainted image.
    """

    # Préparation du prompt
    style_description = consts.STYLES.get(style_key, style_key)
    improved_prompt = choose_best_strategy(prompt, mode=mode, input_image=image_base, mask_image=mask_base)

    full_prompt = f"{improved_prompt}, {style_description}"

    # Hashs pour le cache
    image_base64 = image_to_base64(image_base)
    mask_base64 = image_to_base64(mask_base)
    image_hash = hashlib.sha256(image_base64.encode()).hexdigest()
    mask_hash = compute_mask_hash(mask_base64)

    params = {
        "prompt": prompt,
        "style_key": style_key,
        "mode": mode,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "input_image_hash": image_hash,
        "mask_hash": mask_hash,
    }

    # Vérifie le cache
    cached = get_cached_image(**params)
    if cached:
        print(" Image trouvée dans le cache global (inpainting).")
        # Décoder le base64 du cache en image PIL
        cached_image = Image.open(io.BytesIO(base64.b64decode(cached))).convert("RGB")
        return cached_image

    print("️ Génération d'une nouvelle image (inpainting non trouvée dans le cache)...")

    # Initialisation du pipeline
    pipeline = get_lcm_model_pipeline()
    components = pipeline.components
    inpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    # Génération
    result = inpainting_pipeline(
        image=image_base,
        mask_image=mask_base,
        prompt=full_prompt,
        negative_prompt="bad anatomy, deformed, ugly, disfigured, blurry",
        num_inference_steps=num_inference_steps,
        guidance_scale=guidance_scale,
        strength=0.8,
        num_images_per_prompt=1,
    )

    inpainted_image = result.images[0]

    # Enregistre dans le cache (en base64)
    image_base64_output = image_to_base64(inpainted_image)
    save_image_to_cache(image_base64_output, **params)
    print(" Image sauvegardée dans le cache global (inpainting).")

    return inpainted_image


