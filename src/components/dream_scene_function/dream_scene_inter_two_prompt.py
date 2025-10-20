
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline

import torch
import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import src.user_consts as consts
from tqdm import tqdm
from src.components.create_video_from_images import create_video_from_list_of_images

# Fonction de SLERP (interpolation sphérique entre deux vecteurs)
def slerp(v0, v1, num, t0=0, t1=1):
    """
    Méthode d'interpolation sphérique entre deux tenseurs v0 et v1.

    Args:
        v0:
        v1:
        num:
        t0:
        t1:

    Returns:
        torch.Tensor: tenseur interpolé entre v0 et v1
    """
    v0 = v0.detach().cpu().numpy()
    v1 = v1.detach().cpu().numpy()

    def interpolation(t, v0, v1, DOT_THRESHOLD=0.9995):
        dot = np.sum(v0 * v1 / (np.linalg.norm(v0) * np.linalg.norm(v1)))
        if np.abs(dot) > DOT_THRESHOLD:
            v2 = (1 - t) * v0 + t * v1
        else:
            theta_0 = np.arccos(dot)
            sin_theta_0 = np.sin(theta_0)
            theta_t = theta_0 * t
            sin_theta_t = np.sin(theta_t)
            s0 = np.sin(theta_0 - theta_t) / sin_theta_0
            s1 = sin_theta_t / sin_theta_0
            v2 = s0 * v0 + s1 * v1
        return v2

    t = np.linspace(t0, t1, num)
    v3 = torch.tensor(np.array([interpolation(t[i], v0, v1) for i in range(num)]))
    return v3

# Fonction pour créer un masque aléatoire sur une image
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
    x = random.randint(0, width - mask_width)
    y = random.randint(0, height - mask_height)

    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)
    shape = [(x, y), (x + mask_width, y + mask_height)]
    draw.rectangle(shape, fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(blur_radius))
    return mask

def dream_scene_interpolation_two_prompt(idx, scene, out_fpath):
    """
    Genere une scène vidéo en interpolant entre deux prompts.

    Args:
        idx:
        scene:
        out_fpath:

    Returns:
        None
    """
    print("scene", idx, "=>", scene)
    duration = scene['end'] - scene['start']

    # Générer deux prompts pour l'interpolation
    base_prompt = scene['text'].strip()
    prompts = [
        base_prompt + ", oil painting, warm colors, detailed, atmospheric",
        base_prompt + ", high resolution"
    ]

    negative_prompts = [
        "poorly drawn, lowres, blurry, bad anatomy",
        "poorly drawn, lowres, blurry, bad anatomy"
    ]

    pipeline = get_lcm_model_pipeline()
    device = getattr(pipeline, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    batch_size = len(prompts)
    num_interpolation_steps = 24
    #max(1, int(round(consts.FPS * duration)))

    # Générer les embeddings des prompts positifs et négatifs
    prompts_tokens = pipeline.tokenizer(
        prompts,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    prompts_embeds = pipeline.text_encoder(prompts_tokens.input_ids.to(device))[0]

    negative_prompts_tokens = pipeline.tokenizer(
        negative_prompts,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    negative_prompts_embeds = pipeline.text_encoder(negative_prompts_tokens.input_ids.to(device))[0]

    # Créer les latents sans dimension batch supplémentaire
    height = getattr(pipeline, "height", 512)
    width = getattr(pipeline, "width", 512)

    generator = torch.Generator(device=device)
    generator.manual_seed(random.randint(0, 2 ** 31 - 1))

    latents = torch.randn(
        (1, pipeline.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=device,
    )

    # Interpoler les embeddings
    interpolated_prompt_embeds = []
    interpolated_negative_prompts_embeds = []
    for i in range(batch_size - 1):
        interpolated_prompt_embeds.append(
            slerp(prompts_embeds[i], prompts_embeds[i + 1], num_interpolation_steps)
        )
        interpolated_negative_prompts_embeds.append(
            slerp(negative_prompts_embeds[i], negative_prompts_embeds[i + 1], num_interpolation_steps)
        )

    interpolated_prompt_embeds = torch.cat(interpolated_prompt_embeds, dim=0).to(device)
    interpolated_negative_prompts_embeds = torch.cat(interpolated_negative_prompts_embeds, dim=0).to(device)

    list_of_images = []
    previous_image = None

    # Génération avec masques inpainting
    for i, (prompt_emb, neg_emb) in enumerate(tqdm(zip(interpolated_prompt_embeds, interpolated_negative_prompts_embeds), total=num_interpolation_steps)):
        prompt_emb = prompt_emb.unsqueeze(0)
        neg_emb = neg_emb.unsqueeze(0)

        image_args = dict(
            height=height,
            width=width,
            prompt_embeds=prompt_emb,
            negative_prompt_embeds=neg_emb,
            num_images_per_prompt=1,
            num_inference_steps=4,
            guidance_scale=1.0,
            generator=generator,
            latents=latents,
        )

        # Générer image de base ou appliquer inpainting
        if previous_image is not None:
            mask = create_mask_from_image(previous_image)
            image_args["image"] = previous_image
            image_args["mask_image"] = mask

        result = pipeline(**image_args)
        current_image = result.images[0]
        list_of_images.append(current_image)
        previous_image = current_image

    create_video_from_list_of_images(list_of_images, duration, out_fpath)
