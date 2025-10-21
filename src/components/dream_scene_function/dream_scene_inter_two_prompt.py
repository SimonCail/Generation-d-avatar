from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
import torch
import numpy as np
from tqdm import tqdm
from src.components.create_video_from_images import create_video_from_list_of_images
from src.components.dream_scene_function.prompt_engineering import enhance_prompt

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
    base_prompt = scene["text"].strip()

    enhanced_prompt1 = enhance_prompt(base_prompt)

    # Nettoyage de la sortie (empêche le modèle de renvoyer la consigne)
    if "User prompt:" in enhanced_prompt1:
        enhanced_prompt1 = enhanced_prompt1.split("User prompt:")[-1].strip()

    if "You are an expert" in enhanced_prompt1:
        enhanced_prompt1 = enhanced_prompt1.split("You are an expert")[-1].strip()

    # Optionnel : supprimer les phrases de consigne restantes
    if "Rewrite the user's prompt" in enhanced_prompt1:
        enhanced_prompt1 = enhanced_prompt1.split("Rewrite the user's prompt")[-1].strip()

    # Si le modèle ne renvoie rien de propre, repli sur le prompt original
    if len(enhanced_prompt1) < 10:
        enhanced_prompt1 = base_prompt

    print(enhanced_prompt1)

    prompts = [base_prompt, enhanced_prompt1]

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
    print(f"[INFO] Vidéo enregistrée : {out_fpath}")
