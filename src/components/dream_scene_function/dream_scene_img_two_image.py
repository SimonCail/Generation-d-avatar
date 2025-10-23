import imageio.v3 as iio
import os
import src.user_consts as consts
import base64
import io
import uuid
from PIL import Image

from lib.fastsdcpu.pipelines.lcm import get_image_to_image_pipeline, get_lcm_model_pipeline
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy

TARGET_SIZE = (512, 512)

def dream_scene_img_two_image(prompt, style_key, image_base64):
    """
    Génère une image en utilisant un pipeline img2img, à partir d'un prompt,
    d'un style et d'une image d'entrée en base64.
    """
    pipeline_img2img = get_image_to_image_pipeline(get_lcm_model_pipeline())
    try:
        image_bytes = base64.b64decode(image_base64)
        buffer = io.BytesIO(image_bytes)
        input_image = Image.open(buffer).convert("RGB")
    except Exception as e:
        print(f"Erreur lors du décodage de l'image base64 d'entrée : {e}")
        return None

    try:
        if input_image.size != TARGET_SIZE:
            print(f"Redimensionnement de l'image d'entrée de {input_image.size} à {TARGET_SIZE}")
            input_image = input_image.resize(TARGET_SIZE, Image.Resampling.LANCZOS)

    except Exception as e:
        print(f"Erreur lors du redimensionnement de l'image : {e}")
        return None

    style_description = consts.STYLES.get(style_key, style_key)

    prompt =  choose_best_strategy(prompt, mode="img2img")

    full_prompt = f"{prompt}, {style_description}"
    print(f"Génération Img2Img pour le prompt : {full_prompt}")

    result = pipeline_img2img(
        image=input_image,
        prompt=full_prompt,
        negative_prompt="bad anatomy, deformed, ugly, disfigured",
        num_inference_steps=4,
        guidance_scale=1,
    )
    generated_image = result.images[0]

    try:
        output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
        os.makedirs(output_dir, exist_ok=True)
        filename = f"{uuid.uuid4()}.png"
        out_fpath = os.path.join(output_dir, filename)
        iio.imwrite(out_fpath, generated_image)
        print(f"Image sauvegardée ici : {out_fpath}")
    except Exception as e:
        print(f"Erreur lors de la sauvegarde de l'image : {e}")

    try:
        buffer = io.BytesIO()
        generated_image.save(buffer, format="PNG")
        image_bytes = buffer.getvalue()
        image_base64_output = base64.b64encode(image_bytes).decode('utf-8')
        return image_base64_output

    except Exception as e:
        print(f"Erreur lors de l'encodage en base64 : {e}")
        return None