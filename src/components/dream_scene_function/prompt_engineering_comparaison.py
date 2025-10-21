import torch
import numpy as np
from PIL import Image, ImageStat, ImageFilter
from src.components.dream_scene_function.prompt_engineering import enhance_prompt, enhance_prompt_keywords
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage


# === Initialisation globale une seule fois ===
print("Chargement du modèle")

GLOBAL_LCM_PIPELINE = get_lcm_model_pipeline()
GLOBAL_TOKENIZER = GLOBAL_LCM_PIPELINE.tokenizer
GLOBAL_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GLOBAL_TXT_MODEL = LCMTextToImage()
GLOBAL_TXT_MODEL.init()

print("[INIT] ✅ Modèle et pipeline prêts.")


# --- Utils ---
def clip_safe_text(prompt: str, tokenizer, max_tokens: int = 77) -> str:
    """
    Coupe le prompt à 77 tokens max (limite CLIP) sans supprimer le sens.
    """
    enc = tokenizer(prompt, truncation=True, max_length=max_tokens, return_tensors="pt")
    safe = tokenizer.batch_decode(enc["input_ids"], skip_special_tokens=True)[0]
    return safe.strip()


def image_quality_score(image):
    """
    Calcule un score simple basé sur contraste + netteté.
    """
    gray = image.convert("L")
    contrast = ImageStat.Stat(gray).stddev[0]
    sharpness = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    return contrast + sharpness


# --- Test pour Text2Image ---
def test_txt2img(prompt, enhance_func):
    """
    Génère une image via LCMTextToImage (ne supporte pas generator).
    """
    lcm_diffusion_setting = LCMDiffusionSetting()
    enhanced_prompt = clip_safe_text(enhance_func(prompt), GLOBAL_TOKENIZER)
    lcm_diffusion_setting.prompt = enhanced_prompt

    # Pas de generator ici
    result = GLOBAL_TXT_MODEL.generate(lcm_diffusion_setting=lcm_diffusion_setting)

    img = result[0]
    if not isinstance(img, Image.Image):
        img = Image.fromarray(img)
    return image_quality_score(img)


# --- Test pour Img2Img (supporte generator) ---
def test_img2img(prompt, input_image, enhance_func, seed=42):
    pipeline = get_image_to_image_pipeline(GLOBAL_LCM_PIPELINE)
    prompt_enhanced = clip_safe_text(enhance_func(prompt), GLOBAL_TOKENIZER)

    generator = torch.Generator(device=GLOBAL_DEVICE).manual_seed(seed)

    out = pipeline(
        image=input_image,
        prompt=prompt_enhanced,
        negative_prompt="bad anatomy, deformed, ugly, disfigured",
        num_inference_steps=3,
        guidance_scale=1,
        generator=generator,
    )
    img = out.images[0]
    return image_quality_score(img)


# --- Test pour Interpolation (supporte generator) ---
def test_interpolation(prompt: str, enhance_func, seed=42) -> float:
    """
    Teste une interpolation simple entre le prompt brut et le prompt amélioré.
    """
    pipeline = GLOBAL_LCM_PIPELINE
    device = GLOBAL_DEVICE

    enhanced_prompt = enhance_func(prompt)
    safe_prompt = clip_safe_text(enhanced_prompt, pipeline.tokenizer)

    prompts = [prompt, safe_prompt]
    tokens = pipeline.tokenizer(
        prompts,
        padding="max_length",
        max_length=pipeline.tokenizer.model_max_length,
        truncation=True,
        return_tensors="pt",
    )
    embeds = pipeline.text_encoder(tokens.input_ids.to(device))[0]

    # Une seule frame intermédiaire
    t = [0.5]
    generator = torch.Generator(device=device).manual_seed(seed)

    scores = []
    for ti in t:
        emb = (1 - ti) * embeds[0] + ti * embeds[1]
        out = pipeline(
            height=512,
            width=512,
            prompt_embeds=emb.unsqueeze(0),
            num_inference_steps=3,
            guidance_scale=1,
            generator=generator,
        )
        img = out.images[0]
        scores.append(image_quality_score(img))

    return np.mean(scores)


# --- Sélecteur intelligent ---
def choose_best_strategy(prompt, mode="txt2img", input_image=None):
    print(f"Sélection de stratégie ({mode}) pour : {prompt}")

    seed_ai = 42
    seed_kw = 43

    if mode == "txt2img":
        score_ai = test_txt2img(prompt, enhance_prompt)
        score_kw = test_txt2img(prompt, enhance_prompt_keywords)

    elif mode == "interpolation":
        score_ai = test_interpolation(prompt, enhance_prompt, seed_ai)
        score_kw = test_interpolation(prompt, enhance_prompt_keywords, seed_kw)

    elif mode == "img2img" and input_image is not None:
        score_ai = test_img2img(prompt, input_image, enhance_prompt, seed_ai)
        score_kw = test_img2img(prompt, input_image, enhance_prompt_keywords, seed_kw)

    else:
        score_ai = test_txt2img(prompt, enhance_prompt)
        score_kw = test_txt2img(prompt, enhance_prompt_keywords)

    print(f"Scores → IA: {score_ai:.2f} | Mots-clés: {score_kw:.2f}")

    if abs(score_ai - score_kw) < 0.05:
        print("⚖️ Scores équivalents, préférence IA par défaut.")
        return clip_safe_text(enhance_prompt(prompt), GLOBAL_TOKENIZER)

    if score_ai > score_kw:
        print("✅ Choix final : stratégie IA")
        return clip_safe_text(enhance_prompt(prompt), GLOBAL_TOKENIZER)
    else:
        print("✅ Choix final : stratégie mots-clés")
        return clip_safe_text(enhance_prompt_keywords(prompt), GLOBAL_TOKENIZER)
