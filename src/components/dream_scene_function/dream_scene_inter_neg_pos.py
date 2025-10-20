from diffusers import StableDiffusionPipeline

from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.components.create_video_from_images import create_video_from_list_of_images, combine_multiple_mp4_files

import json
import os
import src.user_consts as consts
import PIL
from PIL import Image
import torch
from tqdm import tqdm

# Taille des images générées
height = 512
width = 512
def dream_scene_inter_pos_neg(idx, scene, out_fpath):
    """
    Genere une scène vidéo en interpolant entre des embeddings de prompts positifs et négatifs.

    Args:
        idx:
        scene:
        out_fpath:

    Returns:
        None
    """
    import numpy as np
    pipeline = get_lcm_model_pipeline()
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()
    print("scene", idx, "=>", scene)
    duration = scene['end'] - scene['start']
    prompt = scene['text'].strip()
    prompt = prompt if prompt else "still frame, cinematic"

    nb_images = 8
    #max(1, int(round(consts.FPS * duration)))

    negative_prompt = (
        "poorly drawn, cartoon, 2d, disfigured, bad art, deformed, extra limbs, "
        "close up, black and white, weird colors, blurry, lowres"
    )

    # On génère les embeddings des prompts positifs et négatifs
    prompt_tokens = pipeline.tokenizer(
        prompt,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    prompt_embeds = pipeline.text_encoder(prompt_tokens.input_ids.to(model.device))[0]

    negative_tokens = pipeline.tokenizer(
        negative_prompt,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    negative_prompt_embeds = pipeline.text_encoder(negative_tokens.input_ids.to(model.device))[0]

    # On initialise les latents
    generator = torch.Generator(device=model.device).manual_seed(42)
    latents = torch.randn(
        (1, pipeline.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=model.device,
    )

    # On crée les embeddings intermédiaires en interpolant entre les prompts positifs et négatifs
    step_size = 0.005
    walked_embeddings = []
    for i in range(nb_images):
        walked_embeddings.append(
            [prompt_embeds + step_size * i, negative_prompt_embeds + step_size * i]
        )

    # Génération des images
    list_of_images = []
    num_inference_steps = getattr(lcm_diffusion_setting, "num_inference_steps", 1)
    guidance_scale = getattr(lcm_diffusion_setting, "guidance_scale", 0.5)
    for emb in tqdm(walked_embeddings):
        out = pipeline(
            height=height,
            width=width,
            num_images_per_prompt=1,
            prompt_embeds=emb[0],
            negative_prompt_embeds=emb[1],
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            generator=generator,
            latents=latents,
        )
        list_of_images.append(out.images[0])

    create_video_from_list_of_images(list_of_images, duration, out_fpath)
