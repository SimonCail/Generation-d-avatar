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



def dream_scene_txt_two_image(idx, scene, out_fpath):
    """
    Genere une scène vidéo à partir d'une description textuelle en utilisant une approche text-to-image.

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

    # génère une seule image à partir du prompt
    lcm_diffusion_setting.prompt = prompt
    result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
    image = result[0]  # PIL.Image

    # nombre d'images pour couvrir la durée à FPS constant
    nb_images = max(1, int(round(consts.FPS * duration)))

    # duplique l'image générée pour créer une liste d'images
    list_of_images = [image.copy() for _ in range(nb_images)]


    create_video_from_list_of_images(list_of_images, duration, out_fpath)

