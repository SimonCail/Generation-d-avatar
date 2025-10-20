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


import random
from PIL import Image, ImageDraw, ImageFilter

def dream_scene_with_mask(idx, scene, out_fpath):
    """
    Genere une scène vidéo en utilisant l'inpainting avec des masques aléatoires.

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

    # Initialise le pipeline LCM (pour Text-to-Image)
    pipeline = get_lcm_model_pipeline()

    # Génère la première image (Image 0) avec Text-to-Image
    print(f"Génération de la première image (Text2Image) avec prompt: '{prompt}'")
    result = pipeline(prompt=prompt, num_inference_steps=4, guidance_scale=1.0) # Augmente les steps à 4 pour un meilleur résultat
    first_image = result.images[0]  # PIL.Image

    # Calcul du nombre total d'images
    nb_total_images = max(1, int(round(consts.FPS * duration)))
    nb_inpainting_steps = nb_total_images - 1
    list_of_images = [first_image]

    components = pipeline.components
    inpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    # Génération des images suivantes avec Inpainting
    prev_image = first_image
    print(f"Génération des {nb_inpainting_steps} images suivantes (Inpainting)...")
    for i in range(1):
        # Création du masque aléatoire
        mask_image = create_mask_from_image(prev_image)

        # Application de l'Inpainting
        result_images = inpainting_pipeline(
            image=prev_image,
            mask_image=mask_image,
            prompt=prompt, # Garde le même prompt pour maintenir le thème
            negative_prompt="bad anatomy, deformed, ugly, disfigured, blurry",
            num_inference_steps=4,
            guidance_scale=1.0,
            num_images_per_prompt=1,
        )
        next_image = result_images.images[0]
        list_of_images.append(next_image)
        prev_image = next_image

    # Création de la vidéo
    print(f"Création de la vidéo avec {len(list_of_images)} images pour une durée de {duration:.2f}s...")
    create_video_from_list_of_images(list_of_images, duration, out_fpath)


# ===== Fonction pour générer le masque aléatoire =====
def create_mask_from_image(image, mask_size_ratio=0.3, blur_radius=20):
    """
    Crée un masque aléatoire sur une image donnée.

    Args:
        image:
        mask_size_ratio:
        blur_radius:

    Returns:
        mask (PIL.Image): masque binaire avec des zones blanches indiquant les régions à inpainter
    """
    width, height = image.size

    mask_width = int(width * mask_size_ratio)
    mask_height = int(height * mask_size_ratio)

    # Position aléatoire du masque
    x = random.randint(0, width - mask_width)
    y = random.randint(0, height - mask_height)

    # Créer un masque vide
    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)

    # Dessiner un rectangle blanc (255 = blanc/masqué) à la position aléatoire
    shape = [
        (x, y),
        (x + mask_width, y + mask_height)
    ]
    draw.rectangle(shape, fill=255)

    mask = mask.filter(ImageFilter.GaussianBlur(blur_radius))

    return mask

def generate_inpainted_image(prompt : str , init_image : Image , mask_image : Image) -> Image:
    """
    Génère une image inpaintée à partir d'une image initiale et d'un masque.

    Args:
        prompt (str): Le prompt textuel pour guider l'inpainting.
        init_image (PIL.Image): L'image initiale à inpainter.
        mask_image (PIL.Image): Le masque binaire indiquant les régions à inpainter.

    Returns:
        PIL.Image: L'image inpaintée résultante.
    """
    # Initialise le pipeline LCM (pour Text-to-Image)
    pipeline = get_lcm_model_pipeline()

    components = pipeline.components
    inpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    # Application de l'Inpainting
    result_images = inpainting_pipeline(
        image=init_image,
        mask_image=mask_image,
        prompt=prompt,
        negative_prompt="bad anatomy, deformed, ugly, disfigured, blurry",
        num_inference_steps=4,
        guidance_scale=1.0,
        num_images_per_prompt=1,
    )
    inpainted_image = result_images.images[0]
    return inpainted_image
