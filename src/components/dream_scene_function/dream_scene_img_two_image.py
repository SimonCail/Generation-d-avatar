from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from diffusers import StableDiffusionPipeline, StableDiffusionInpaintPipeline

from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline
from src.components.create_video_from_images import create_video_from_list_of_images, combine_multiple_mp4_files

import json
import os
import src.user_consts as consts
import PIL
import torch

# Génération d'une scène par image-to-image
def dream_scene_img_two_image(idx, scene, out_fpath):
    """
    Genere une scène vidéo à partir d'une description textuelle en utilisant une approche image-à-image.

    Args:
        idx:
        scene:
        out_fpath:

    Returns:
        None
    """
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()
    print("scene", idx, "=>", scene)
    duration = scene['end'] - scene['start']
    prompt = scene['text'].strip()
    prompt = prompt if prompt else "still frame, cinematic"

    # Initialisation du pipeline de génération d'images
    pipeline = get_lcm_model_pipeline()
    lcm_diffusion_setting.prompt = prompt
    result = pipeline(prompt=prompt, num_inference_steps=1, guidance_scale=1)
    first_image = result.images[0]  # PIL.Image

    nb_images = max(1, int(round(consts.FPS * duration)))
    list_of_images = [first_image]

    # Initialisation du pipeline image-to-image
    img_to_img_pipeline = get_image_to_image_pipeline(pipeline)

    # Génération des images intermédiaires
    prev_image = first_image
    for _ in range(nb_images - 1):
        result_images = img_to_img_pipeline(
            image=prev_image,
            prompt=prompt,
            negative_prompt="bad anatomy, deformed, ugly, disfigured",
            num_inference_steps=4,
            guidance_scale=1,
            num_images_per_prompt=1,
        )
        next_image = result_images.images[0]
        list_of_images.append(next_image)
        prev_image = next_image

    create_video_from_list_of_images(list_of_images, duration, out_fpath)