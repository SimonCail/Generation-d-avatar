from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
import torch
import numpy as np
from tqdm import tqdm
from src.components.create_video_from_images import create_video_from_list_of_images
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy

import os
from src.components.dream_scene_function.utils.cache import make_cache_key, load_from_disk_cache, save_to_disk_cache
from src.components.dream_scene_function.utils.save_metadata import save_generation_metadata


# --- Spherical interpolation ---
def slerp(v0, v1, num, t0=0, t1=1):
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
            s0 = np.sin(theta_0 - theta_t) / sin_theta_0
            s1 = np.sin(theta_t) / sin_theta_0
            v2 = s0 * v0 + s1 * v1
        return v2

    t = np.linspace(t0, t1, num)
    return torch.tensor(np.array([interpolation(ti, v0, v1) for ti in t]))

# --- Main interpolation function ---
def dream_scene_interpolation_two_prompt(idx, scene, out_fpath):
    """
    Génère une interpolation fluide entre deux prompts textuels.
    """
    print("scene", idx, "=>", scene)
    duration = scene['end'] - scene['start']

    # === Prompts à interpoler ===
    base_prompt_origin = scene["text"].strip()

    base_prompt = choose_best_strategy(base_prompt_origin, interpolation_type="double_prompt" ,mode="interpolation")

    print(base_prompt)

    prompts = [base_prompt_origin, base_prompt]

    negative_prompts = [
        "poorly drawn, cartoon, 2d, sketch, anime, disfigured, bad art, deformed, lowres, blurry",
        "poorly drawn, cartoon, 2d, sketch, anime, disfigured, bad art, deformed, lowres, blurry"
    ]

    # === Initialisation du pipeline ===
    pipeline = get_lcm_model_pipeline()
    device = getattr(pipeline, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    num_interpolation_steps = 24
    num_inference_steps = 4
    guidance_scale = 1.0
    height, width = 512, 512
    seed = 42

    params = {
        "task": "interpolation",
        "type": "double_prompt",
        "guidance_scale": guidance_scale,
        "num_inference_steps": num_inference_steps,
        "num_interpolation_steps": num_interpolation_steps,
        "seed": seed,
        "height": height,
        "width": width,
    }
    key = make_cache_key(base_prompt_origin + base_prompt, params)
    cache_path = os.path.join("static/cache", f"{key}.mp4")

    if os.path.exists(cache_path):
        print(f"🎬 Vidéo trouvée dans le cache : {cache_path}")
        return cache_path

    # === Encodage des prompts ===
    prompts_tokens = pipeline.tokenizer(
        prompts,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    prompts_embeds = pipeline.text_encoder(prompts_tokens.input_ids.to(device))[0]

    negative_tokens = pipeline.tokenizer(
        negative_prompts,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    negative_embeds = pipeline.text_encoder(negative_tokens.input_ids.to(device))[0]

    # === Préparation des latents ===
    generator = torch.Generator(device=device).manual_seed(42)
    latents = torch.randn(
        (1, pipeline.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=device,
    )

    # === Interpolation (slerp) ===
    interpolated_prompt_embeds = slerp(prompts_embeds[0], prompts_embeds[1], num_interpolation_steps)
    interpolated_neg_embeds = slerp(negative_embeds[0], negative_embeds[1], num_interpolation_steps)
    interpolated_prompt_embeds = interpolated_prompt_embeds.to(device)
    interpolated_neg_embeds = interpolated_neg_embeds.to(device)

    # === Génération d’images ===
    list_of_images = []
    for i, (p_emb, n_emb) in enumerate(tqdm(zip(interpolated_prompt_embeds, interpolated_neg_embeds),
                                            total=num_interpolation_steps, desc="Interpolation")):
        with torch.no_grad():
            out = pipeline(
                height=height,
                width=width,
                num_images_per_prompt=1,
                prompt_embeds=p_emb.unsqueeze(0),
                negative_prompt_embeds=n_emb.unsqueeze(0),
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                generator=generator,
                latents=latents,
            )
        list_of_images.append(out.images[0])

    # === Création de la vidéo ===
    create_video_from_list_of_images(list_of_images, duration, out_fpath)

    from src.components.dream_scene_function.utils.cache_index import register_cache_entry

    if os.path.exists(out_fpath):
        # Sauvegarde miniature (facultatif mais utile)
        save_to_disk_cache(key, list_of_images[0])

        # Sauvegarde métadonnées dans cache_index.json
        metadata = {
            "prompt": f"{base_prompt_origin} → {base_prompt}",
            "task": "interpolation",
            "type": "double_prompt",
            "seed": seed,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "num_interpolation_steps": num_interpolation_steps,
            "height": height,
            "width": width,
            "image_path": out_fpath,
        }

        register_cache_entry(key, metadata)
        print(f" Cache indexé dans cache_index.json : {key[:12]}")
    print(f"Vidéo enregistrée : {out_fpath}")
