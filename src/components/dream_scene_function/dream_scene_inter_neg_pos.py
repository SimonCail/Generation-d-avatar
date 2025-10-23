from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.components.create_video_from_images import create_video_from_list_of_images
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
from src.components.dream_scene_function.utils.cache_index import get_cached_video, save_video_to_cache

import torch
from tqdm import tqdm
import os

height = 512
width = 512


def dream_scene_inter_pos_neg(idx, scene, out_fpath):
    """
    Génère une vidéo interpolée entre un prompt positif et négatif,
    avec gestion du cache global via get_cached_video() / save_video_to_cache().
    """

    pipeline = get_lcm_model_pipeline()
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()

    print(f" Scene {idx} → {scene}")
    duration = scene['end'] - scene['start']
    prompt = scene.get('text', '').strip() or "still frame, cinematic"

    # Choix du meilleur prompt avec ta fonction IA/keywords
    prompt = choose_best_strategy(prompt, interpolation_type="pos_neg", mode="interpolation")
    nb_images = 24

    negative_prompt = (
        "poorly drawn, cartoon, 2d, disfigured, bad art, deformed, extra limbs, "
        "close up, black and white, weird colors, blurry, lowres"
    )

    # === Paramètres de génération pour la clé de cache ===
    params = {
        "prompt": prompt,
        "mode": "interpolation",
        "type": "pos_neg",
        "num_inference_steps": getattr(lcm_diffusion_setting, "num_inference_steps", 4),
        "guidance_scale": getattr(lcm_diffusion_setting, "guidance_scale", 1.0),
        "nb_images": nb_images,
        "duration": duration,
    }

    # === Vérifie si la vidéo est déjà en cache ===
    cached_path = get_cached_video(**params)
    if cached_path:
        print(f" Vidéo trouvée dans le cache : {cached_path}")
        cached_path_norm = os.path.normpath(cached_path)
        out_fpath_norm = os.path.normpath(out_fpath)

        if os.path.abspath(cached_path_norm) != os.path.abspath(out_fpath_norm):
            os.makedirs(os.path.dirname(out_fpath_norm), exist_ok=True)
            try:
                os.link(cached_path_norm, out_fpath_norm)
            except Exception:
                import shutil
                shutil.copy(cached_path_norm, out_fpath_norm)
        else:
            print("⚠️  Fichier identique — copie ignorée (déjà dans le bon emplacement)")
        return cached_path

    print(" Génération d'une nouvelle interpolation pos/neg (non trouvée dans le cache)...")

    # === Génération standard ===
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

    generator = torch.Generator(device=model.device).manual_seed(42)
    latents = torch.randn(
        (1, pipeline.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=model.device,
    )

    step_size = 0.01
    walked_embeddings = [
        [prompt_embeds + step_size * i, negative_prompt_embeds + step_size * i]
        for i in range(nb_images)
    ]

    list_of_images = []
    num_inference_steps = params["num_inference_steps"]
    guidance_scale = params["guidance_scale"]

    for emb in tqdm(walked_embeddings, desc="Interpolation pos/neg"):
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

    # === Création + sauvegarde vidéo ===
    os.makedirs(os.path.dirname(out_fpath), exist_ok=True)
    create_video_from_list_of_images(list_of_images, duration, out_fpath)
    print(f" Vidéo générée : {out_fpath}")

    # === Enregistrement dans le cache global ===
    save_video_to_cache(out_fpath, **params)
    print(f" Vidéo sauvegardée dans le cache global.")

    return out_fpath
