from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.components.create_video_from_images import create_video_from_list_of_images
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
from src.components.dream_scene_function.utils.cache_index import get_cached_video, save_video_to_cache

import torch
import numpy as np
from tqdm import tqdm
import os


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
            sin_theta_t = np.sin(theta_t)
            s0 = np.sin(theta_0 - theta_t) / sin_theta_0
            s1 = sin_theta_t / sin_theta_0
            v2 = s0 * v0 + s1 * v1
        return v2

    t = np.linspace(t0, t1, num)
    return torch.tensor(np.array([interpolation(ti, v0, v1) for ti in t]))


# --- Main interpolation function ---
def dream_scene_interpolation_two_prompt(idx, scene, out_fpath):
    """
    Génère une interpolation fluide entre deux prompts textuels,
    avec gestion du cache global (DiskCache) pour éviter les recalculs inutiles.
    """
    print("🎬 Scene", idx, "→", scene)
    duration = scene['end'] - scene['start']

    # === Prompts à interpoler ===
    base_prompt_origin = scene["text"].strip()
    base_prompt = choose_best_strategy(base_prompt_origin, interpolation_type="double_prompt", mode="interpolation")

    prompts = [base_prompt_origin, base_prompt]
    negative_prompts = [
        "poorly drawn, cartoon, 2d, sketch, anime, disfigured, bad art, deformed, lowres, blurry",
        "poorly drawn, cartoon, 2d, sketch, anime, disfigured, bad art, deformed, lowres, blurry"
    ]

    # === Paramètres ===
    num_interpolation_steps = 1
    num_inference_steps = 4
    guidance_scale = 1.0
    height, width = 512, 512
    seed = 42

    # === Construction des paramètres pour le cache ===
    params = {
        "prompt_start": base_prompt_origin,
        "prompt_end": base_prompt,
        "mode": "interpolation",
        "type": "two_prompt",
        "num_frames": num_interpolation_steps,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "duration": duration,
        "height": height,
        "width": width,
        "seed": seed,
    }

    # === Vérifie si la vidéo est déjà en cache ===
    cached_path = get_cached_video(**params)
    if cached_path:
        print(f"✅ Vidéo trouvée dans le cache : {cached_path}")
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
            print("⚠️  Fichier déjà au bon emplacement (copie ignorée).")

        return cached_path

    print("⚙️ Génération d'une nouvelle interpolation entre deux prompts (non trouvée dans le cache)...")

    # === Initialisation du pipeline ===
    pipeline = get_lcm_model_pipeline()
    device = getattr(pipeline, "device", torch.device("cuda" if torch.cuda.is_available() else "cpu"))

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
    generator = torch.Generator(device=device).manual_seed(seed)
    latents = torch.randn(
        (1, pipeline.unet.config.in_channels, height // 8, width // 8),
        generator=generator,
        device=device,
    )

    # === Interpolation (slerp) ===
    interpolated_prompt_embeds = slerp(prompts_embeds[0], prompts_embeds[1], num_interpolation_steps).to(device)
    interpolated_neg_embeds = slerp(negative_embeds[0], negative_embeds[1], num_interpolation_steps).to(device)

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

    # === Création + sauvegarde vidéo ===
    os.makedirs(os.path.dirname(out_fpath), exist_ok=True)
    create_video_from_list_of_images(list_of_images, duration, out_fpath)
    print(f"🎞️ Vidéo générée : {out_fpath}")

    # === Enregistrement dans le cache global ===
    save_video_to_cache(out_fpath, **params)
    print(f"💾 Vidéo sauvegardée dans le cache global.")

    return out_fpath
