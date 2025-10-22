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
GLOBAL_DEVICE = torch.device("cpu")

GLOBAL_TXT_MODEL = LCMTextToImage()
GLOBAL_TXT_MODEL.init()

print("Modèle et pipeline prêts.")


# --- Utils ---
def clip_safe_text(prompt: str, tokenizer, max_tokens: int = 77) -> str:
    """
    Coupe le prompt à 77 tokens max (limite CLIP) sans supprimer le sens.
    """
    enc = tokenizer(prompt, truncation=True, max_length=max_tokens, return_tensors="pt")
    safe = tokenizer.batch_decode(enc["input_ids"], skip_special_tokens=True)[0]
    return safe.strip()

def test_lora(prompt, lora_path, enhance_func, seed=42):
    """
    Évalue un prompt pour une tâche text-to-image avec un LoRA personnalisé.
    - Conserve les trigger tokens du LoRA (ex: sks_dog)
    - Applique l'enhancement du prompt sans les effacer
    """
    from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask
    from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
    import torch
    import re

    try:
        # Détecter un mot-clé LoRA de type <sks_xxx> ou similaire
        trigger_match = re.search(r"\b[a-zA-Z0-9_]*sks[a-zA-Z0-9_]*\b", prompt)
        trigger_word = trigger_match.group(0) if trigger_match else None

        enhanced_prompt = clip_safe_text(enhance_func(prompt), GLOBAL_TOKENIZER)
        if trigger_word and trigger_word not in enhanced_prompt:
            enhanced_prompt = f"{trigger_word}, {enhanced_prompt}"
            print(f" Mot-clé LoRA conservé : {trigger_word}")

        print(f" Test LoRA avec prompt amélioré : {enhanced_prompt}")
        print(f"Torch datatype : {torch.float32}")

        lora_config = LCMLora(
            base_model_id="Lykon/dreamshaper-8",
            lcm_lora_id=lora_path
        )

        settings = LCMDiffusionSetting(
            prompt=enhanced_prompt,
            negative_prompt="bad quality, worst quality, blurry, artifacts",
            use_lcm_lora=True,
            lcm_lora=lora_config,
            inference_steps=3,
            image_width=512,
            image_height=512,
            guidance_scale=1.0,
            diffusion_task=DiffusionTask.text_to_image.value,
        )

        model = LCMTextToImage()
        model.init(lcm_diffusion_setting=settings)

        result = model.generate(lcm_diffusion_setting=settings)
        img = result[0]

        if not isinstance(img, Image.Image):
            img = Image.fromarray(img)

        score = image_quality_score(img)

        return score

    except Exception as e:
        print(f"[ERREUR] génération LoRA (CPU) : {e}")
        return 0.0



def test_inpainting(prompt, input_image, mask_image, enhance_func, seed=42):
    """
    Évalue un prompt pour une tâche d’inpainting.
    - Applique l'enhancement du prompt (IA ou mots-clés)
    - Lance le pipeline StableDiffusionInpaintPipeline (basé sur LCM)
    - Retourne un score de qualité basé sur contraste + netteté
    """

    from diffusers import StableDiffusionInpaintPipeline
    import torch

    enhanced_prompt = clip_safe_text(enhance_func(prompt), GLOBAL_TOKENIZER)
    print(f"Test inpainting avec prompt amélioré : {enhanced_prompt}")

    negative_prompt = "bad anatomy, deformed, ugly, disfigured, blurry, low quality, artifacts"

    pipeline = get_lcm_model_pipeline()
    components = pipeline.components
    inpaint_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    generator = torch.Generator(device="cpu").manual_seed(seed)

    try:
        result = inpaint_pipeline(
            prompt=enhanced_prompt,
            image=input_image,
            mask_image=mask_image,
            negative_prompt=negative_prompt,
            num_inference_steps=3,
            guidance_scale=1.0,
            generator=generator,
        )

        inpainted = result.images[0]

        score = image_quality_score(inpainted)

        return score

    except Exception as e:
        print(f"[ERREUR] génération inpainting (CPU) : {e}")
        return 0.0


def image_quality_score(image):
    """
    Calcule un score simple basé sur contraste + netteté.
    """
    gray = image.convert("L")
    contrast = ImageStat.Stat(gray).stddev[0]
    sharpness = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    return contrast + sharpness

def test_txt2animation(prompt, enhance_func, pipeline_animation ,seed=42) -> float:
    """
    Évalue un prompt pour une animation (test simplifié).
    On mesure la cohérence et la qualité sur quelques frames.
    Utilise le pipeline AnimateDiff si disponible.
    """

    pipe = pipeline_animation


    enhanced_prompt = clip_safe_text(enhance_func(prompt), GLOBAL_TOKENIZER)

    print("😱 enhanced pront good")

    negative_prompt = "bad quality, worse quality, low resolution, flickering, blurry, artifacts"
    print(f"🎬 Test animation (CPU) pour prompt : {enhanced_prompt}")

    try:
        generator = torch.Generator(device="cpu").manual_seed(seed)

        # print tt ce qui pourrait etre cuda et pas cpu
        # === Vérification détaillée des devices ===
        print("\n🔍 [DEBUG] Vérification des modules AnimateDiff :")

        try:
            print(f"Pipeline global device: {pipe.device if hasattr(pipe, 'device') else 'N/A'}")

            submodules = {
                "text_encoder": pipe.text_encoder,
                "unet": pipe.unet,
                "vae": pipe.vae,
                "motion_adapter": getattr(pipe, 'motion_adapter', None),
                "scheduler": getattr(pipe, 'scheduler', None)
            }

            for name, module in submodules.items():
                if module is None:
                    print(f" - {name:<15}: ❌ not found")
                    continue

                try:
                    # Essaye d’obtenir le device d’un paramètre du module
                    param_device = next(module.parameters()).device
                    print(f" - {name:<15}:  {param_device}")
                except StopIteration:
                    print(f" - {name:<15}: ⚠️ no parameters (ok pour schedulers)")
                except Exception as e:
                    print(f" - {name:<15}: ⚠️ erreur ({e})")

            # Vérifie les composants critiques
            sample_tensor = torch.randn(1).to("cpu")
            print(f"Sample tensor device: {sample_tensor.device}")

            # Vérifie le générateur
            generator = torch.Generator(device="cpu")
            print(f"Generator device: {generator.device}")

            # Vérifie l’encodage de prompt
            dummy_input = torch.tensor([1]).to("cpu")
            print(f"Prompt tensor device: {dummy_input.device}")

            # Test global de tous les modules
            for name, module in submodules.items():
                if hasattr(module, "device") and getattr(module, "device", None) != torch.device("cpu"):
                    print(f"⚠️ {name} sur {module.device} → devrait être CPU")

        except Exception as e:
            print(f"Erreur lors du debug device: {e}")

        print("Vérification des devices terminée.\n")

        output = pipe(
            prompt=enhanced_prompt,
            negative_prompt=negative_prompt,
            num_frames=2,
            guidance_scale=1.0,
            num_inference_steps=3,
            generator=generator,
        )

        frames = output.frames[0]

        # Score qualité moyen sur les frames générées
        scores = [image_quality_score(frame) for frame in frames]
        avg_score = float(np.mean(scores))
        print(f"📈 Score animation (CPU, {enhance_func.__name__}) : {avg_score:.2f}")
        return avg_score

    except Exception as e:
        print(f"[ERREUR] génération animation (CPU) : {e}")
        return 0.0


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
def test_interpolation(prompt: str, enhance_func, interpolation_type="double_prompt", seed=42) -> float:
    """
    Évalue un prompt via interpolation.
    - interpolation_type = "double_prompt" / "one_prompt" / "pos_neg"
    """
    pipeline = GLOBAL_LCM_PIPELINE
    device = GLOBAL_DEVICE

    enhanced_prompt = enhance_func(prompt)
    safe_prompt = clip_safe_text(enhanced_prompt, pipeline.tokenizer)

    generator = torch.Generator(device=device).manual_seed(seed)
    t = [0.5]  # une seule frame test

    # === Double prompt ===
    if interpolation_type == "double_prompt":
        prompts = [prompt, safe_prompt]
        tokens = pipeline.tokenizer(
            prompts,
            padding="max_length",
            max_length=pipeline.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        embeds = pipeline.text_encoder(tokens.input_ids.to(device))[0]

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

    # === One prompt ===
    elif interpolation_type == "single_prompt":
        latents_start = torch.randn((pipeline.unet.in_channels, 64, 64), device=device)
        latents_end = torch.randn_like(latents_start)
        latent_mid = (latents_start + latents_end) / 2

        out = pipeline(
            prompt=safe_prompt,
            latents=latent_mid.unsqueeze(0),
            num_inference_steps=3,
            guidance_scale=1,
            generator=generator,
        )
        return image_quality_score(out.images[0])

    # === Pos/Neg ===
    elif interpolation_type == "pos_neg":
        """
        Version stable et compatible LCM : pas d'embeddings manuels.
        Utilise un mélange textuel entre prompt positif et négatif.
        """
        print("=== Interpolation pos/neg ===")

        negative_prompt = (
            "poorly drawn, cartoon, 2d, disfigured, bad art, deformed, extra limbs, "
            "black and white, weird colors, blurry, lowres"
        )

        safe_prompt = clip_safe_text(enhance_func(prompt), pipeline.tokenizer)

        # Fusion textuelle : simule une interpolation entre le positif et le négatif
        blended_prompt = (
            f"{safe_prompt}, high quality, detailed, realistic, professional lighting"
        )

        try:
            out = pipeline(
                height=512,
                width=512,
                prompt=blended_prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=3,
                guidance_scale=1,
                generator=generator,
            )

            img = out.images[0]
            return image_quality_score(img)

        except Exception as e:
            print(f"[ERREUR] génération pos/neg : {e}")
            return 0.0


# --- Sélecteur intelligent ---
def choose_best_strategy(prompt, mode="txt2img", interpolation_type="double_prompt", input_image=None, pipeline_animation=None, mask_image=None, **kwargs):
    print(f"Sélection de stratégie ({mode}) pour : {prompt}")

    seed_ai = 42
    seed_kw = 43

    enhanced_ai = enhance_prompt(prompt)
    enhanced_kw = enhance_prompt_keywords(prompt)

    # Utilisation de lamba pour passer la fonction d'amélioration
    if mode == "txt2img":
        score_ai = test_txt2img(enhanced_ai, lambda x: x)
        score_kw = test_txt2img(enhanced_kw, lambda x: x)

    elif mode == "interpolation":
        score_ai = test_interpolation(enhanced_ai, lambda x: x, interpolation_type, seed_ai)
        score_kw = test_interpolation(enhanced_kw, lambda x: x, interpolation_type, seed_kw)

    elif mode == "img2img" and input_image is not None:
        score_ai = test_img2img(enhanced_ai, input_image, lambda x: x, seed_ai)
        score_kw = test_img2img(enhanced_kw, input_image, lambda x: x, seed_kw)

    elif mode == "animation":
        score_ai = test_txt2animation(enhanced_ai, lambda x: x, seed_ai)
        score_kw = test_txt2animation(enhanced_kw, lambda x: x, seed_kw)

    elif mode == "inpainting" and input_image is not None and mask_image is not None:
        score_ai = test_inpainting(enhanced_ai, input_image, mask_image, lambda x: x)
        score_kw = test_inpainting(enhanced_kw, input_image, mask_image, lambda x: x)

    elif mode == "lora" and "lora_path" in kwargs:
        lora_path = kwargs.get("lora_path")
        score_ai = test_lora(enhanced_ai, lora_path, lambda x: x)
        score_kw = test_lora(enhanced_kw, lora_path, lambda x: x)

    else:
        score_ai = test_txt2img(enhanced_ai, lambda x: x)
        score_kw = test_txt2img(enhanced_kw, lambda x: x)

    print(f"Scores → IA: {score_ai:.2f} | Mots-clés: {score_kw:.2f}")

    if abs(score_ai - score_kw) < 0.05:
        print(" Scores équivalents, préférence IA par défaut.")
        return clip_safe_text(enhance_prompt(prompt), GLOBAL_TOKENIZER)

    if score_ai > score_kw:
        print(" Choix final : stratégie IA")
        return clip_safe_text(enhance_prompt(prompt), GLOBAL_TOKENIZER)
    else:
        print(" Choix final : stratégie mots-clés")
        return clip_safe_text(enhance_prompt_keywords(prompt), GLOBAL_TOKENIZER)
