from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from src.components.create_video_from_images import create_video_from_list_of_images
from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
from src.components.dream_scene_function.utils.cache_index import get_cached_video, save_video_to_cache

import torch
from tqdm import tqdm
import numpy as np
import os


def slerp(v0, v1, num, t0=0, t1=1):
    """
    Interpolation sphérique entre deux tenseurs v0 et v1.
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
    interpolated = np.array([interpolation(t[i], v0, v1) for i in range(num)])
    return torch.tensor(interpolated, dtype=torch.float32)


def dream_scene_inter_one_prompt(idx, scene, out_fpath):
    """
    Génère une vidéo interpolée à partir d’un seul prompt,
    avec mise en cache DiskCache pour éviter de regénérer les mêmes vidéos.
    """
    print(f" Scene {idx} → {scene}")

    duration = scene['end'] - scene['start']
    prompt = scene.get('text', '').strip() or "cinematic still frame"

    prompt = choose_best_strategy(prompt, interpolation_type="single_prompt", mode="interpolation")

    # === Paramètres ===
    num_frames = 24
    num_inference_steps = 4
    guidance_scale = 1.0

    # === Clé du cache ===
    params = {
        "prompt": prompt,
        "mode": "interpolation",
        "type": "single_prompt",
        "num_frames": num_frames,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "duration": duration,
    }

    # === Vérifie le cache ===
    cached_path = get_cached_video(**params)
    if cached_path:
        print(f" Vidéo trouvée dans le cache : {cached_path}")

        # On copie le fichier si nécessaire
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
            print(" Fichier déjà au bon emplacement (copie ignorée).")

        return cached_path

    print(" Génération d'une nouvelle interpolation (non trouvée dans le cache)...")

    # === Génération standard ===
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()
    pipeline = get_lcm_model_pipeline()
    lcm_diffusion_setting.prompt = prompt

    device = getattr(pipeline, "device", torch.device("cpu"))
    latents_start = torch.randn((pipeline.unet.in_channels, 64, 64), device=device)
    latents_end = torch.randn_like(latents_start)

    interpolated_latents = slerp(latents_start, latents_end, num_frames).to(device)

    list_of_images = []
    for i, latent in enumerate(tqdm(interpolated_latents, desc="Interpolation sphérique des frames")):
        with torch.no_grad():
            image = pipeline(
                prompt=prompt,
                latents=latent.unsqueeze(0),
                num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale
            ).images[0]
        list_of_images.append(image)

    # === Création + sauvegarde de la vidéo ===
    os.makedirs(os.path.dirname(out_fpath), exist_ok=True)
    create_video_from_list_of_images(list_of_images, duration, out_fpath)
    print(f" Vidéo générée : {out_fpath}")

    # === Enregistrement dans le cache ===
    save_video_to_cache(out_fpath, **params)
    print("Vidéo sauvegardée dans le cache global.")

    return out_fpath
