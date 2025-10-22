import hashlib
import base64
import io
import os
import uuid
from PIL import Image
import imageio.v3 as iio
from diffusers import StableDiffusionInpaintPipeline

from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
from src.components.dream_scene_function.utils import image_to_base64
from src.components.dream_scene_function.utils.cache_index import get_cached_image, save_image_to_cache
import src.user_consts as consts

TARGET_SIZE = (512, 512)

def dream_scene_with_mask(prompt, style_key, image_base64, mask_base64, num_inference_steps=4, guidance_scale=1.0, mode="inpaint"):
    """
    Génère une image en utilisant inpainting (image + mask + prompt + style),
    avec cache global (RAM + JSON sur disque).
    """

    # ==== Construire le prompt final ====
    style_description = consts.STYLES.get(style_key, style_key)
    improved_prompt = choose_best_strategy(prompt, mode=mode)
    full_prompt = f"{improved_prompt}, {style_description}"

    # ==== Préparer les hashs d'entrée ====
    image_hash = hashlib.sha256(image_base64.encode()).hexdigest()
    mask_hash = hashlib.sha256(mask_base64.encode()).hexdigest()

    # ==== Construire les paramètres de cache ====
    params = {
        "prompt": prompt,
        "style_key": style_key,
        "mode": mode,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "input_image_hash": image_hash,
        "mask_hash": mask_hash,
    }

    # ==== Vérifier le cache ====
    cached = get_cached_image(**params)
    if cached:
        print(" Image trouvée dans le cache global (inpainting).")
        return cached

    print(" Génération d'une nouvelle image (inpainting non trouvée dans le cache)...")

    # ==== Décodage des images base64 ====
    try:
        init_image = Image.open(io.BytesIO(base64.b64decode(image_base64))).convert("RGB")
        mask_image = Image.open(io.BytesIO(base64.b64decode(mask_base64))).convert("L")
    except Exception as e:
        print(f"Erreur lors du décodage de l'image ou du masque : {e}")
        return None

    # ==== Redimensionnement cohérent ====
    try:
        if init_image.size != TARGET_SIZE:
            print(f"Redimensionnement de l'image d'entrée de {init_image.size} à {TARGET_SIZE}")
            init_image = init_image.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
        if mask_image.size != TARGET_SIZE:
            mask_image = mask_image.resize(TARGET_SIZE, Image.Resampling.NEAREST)
    except Exception as e:
        print(f" Erreur lors du redimensionnement : {e}")
        return None

    # ==== Chargement du pipeline LCM pour inpainting ====
    pipeline = get_lcm_model_pipeline()
    components = pipeline.components
    inpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    # ==== Génération de l'image ====
    try:
        result = inpainting_pipeline(
            image=init_image,
            mask_image=mask_image,
            prompt=full_prompt,
            negative_prompt="bad anatomy, deformed, ugly, disfigured, blurry",
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=1,
        )
        inpainted_image = result.images[0]
    except Exception as e:
        print(f" Erreur lors de la génération : {e}")
        return None

    # ==== Sauvegarde locale optionnelle ====
    try:
        output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{uuid.uuid4()}.png"
        out_path = os.path.join(output_dir, filename)
        iio.imwrite(out_path, inpainted_image)
        print(f" Image sauvegardée localement : {out_path}")
    except Exception as e:
        print(f" Erreur lors de la sauvegarde locale : {e}")

    # ==== Conversion en base64 ====
    try:
        image_base64_output = image_to_base64(inpainted_image)
    except Exception as e:
        print(f" Erreur lors de la conversion base64 : {e}")
        return None

    # ==== Enregistrement dans le cache global ====
    save_image_to_cache(image_base64_output, **params)
    print(" Image sauvegardée dans le cache global (inpainting).")

    return image_base64_output
