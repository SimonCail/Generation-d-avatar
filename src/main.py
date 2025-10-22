from PIL import Image, ImageDraw
from datetime import datetime
import base64
import io
import os
import uuid
import torch
import random

# --- NOUVEAUX IMPORTS pour le Scoring Esthétique ---
import torch.nn.functional as F
from torchvision import transforms
from torchvision.transforms import functional as TF

try:
    import clip
    from simulacra_fit_linear_model import AestheticMeanPredictionLinearModel

    SCORING_MODELS_AVAILABLE = True
except ImportError as e:
    print(f"--- ATTENTION : Import manquant pour le scoring ({e}). ---")
    print("--- ATTENTION : Le CLASSEMENT SIMULÉ (PLACEHOLDER) sera utilisé. ---")
    SCORING_MODELS_AVAILABLE = False
# --- FIN NOUVEAUX IMPORTS ---

from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif

from diffusers import StableDiffusionInpaintPipeline
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline

# On importe les fonctions de callback pour l'inpainting
from src.components.dream_scene_function.dream_scene_with_mask import generate_inpainted_image

import src.user_consts as consts
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
# On n'importe PLUS les anciennes fonctions, car on met la logique ici
# from components.dream_scene_function.dream_scene_txt_two_image import dream_scene_txt_two_image
# from components.dream_scene_function.dream_scene_img_two_image import dream_scene_img_two_image
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from src.components.dream_scene_function import dream_scene_inter_pos_neg
from src.components.dream_scene_function import dream_scene_inter_one_prompt
from src.components.dream_scene_function import dream_scene_interpolation_two_prompt
from src.user_consts import STYLES

app = Flask(__name__)
CORS(app)

pipeline_cache = {}

OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- MODIFICATION PROGRÈS ---
# Variable globale pour suivre le progrès
current_progress = 0
# --- FIN MODIFICATION ---


# --- DÉBUT BLOC Galerie et Classement (INCHANGÉ) ---
gallery_images = []
MODEL_AESTHETIC_PATH = "models/sac_public_2022_06_29_vit_b_16_linear.pth"


def load_scoring_models():
    # ... (code inchangé) ...
    if 'clip_model' in pipeline_cache:
        return (
            pipeline_cache['clip_model'],
            pipeline_cache['aesthetic_model'],
            pipeline_cache['normalize'],
            pipeline_cache['device']
        )
    if not SCORING_MODELS_AVAILABLE:
        return None, None, None, None
    try:
        print("Chargement des modèles de scoring (une seule fois)...")
        device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        clip_model_name = 'ViT-B/16'
        clip_model, _ = clip.load(clip_model_name, jit=False, device=device)
        clip_model.eval().requires_grad_(False)
        normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                         std=[0.26862954, 0.26130258, 0.27577711])
        aesthetic_model = AestheticMeanPredictionLinearModel(512)
        if not os.path.exists(MODEL_AESTHETIC_PATH):
            print(f"--- ERREUR: Fichier modèle {MODEL_AESTHETIC_PATH} non trouvé! ---")
            raise FileNotFoundError(f"Missing scoring model file: {MODEL_AESTHETIC_PATH}")
        aesthetic_model.load_state_dict(torch.load(MODEL_AESTHETIC_PATH, map_location=device))
        aesthetic_model = aesthetic_model.to(device)
        pipeline_cache['clip_model'] = clip_model
        pipeline_cache['aesthetic_model'] = aesthetic_model
        pipeline_cache['normalize'] = normalize
        pipeline_cache['device'] = device
        print(f"Modèles de scoring chargés sur {device}.")
        return clip_model, aesthetic_model, normalize, device
    except Exception as e:
        print(f"Erreur lors du chargement des modèles de scoring : {e}")
        return None, None, None, None


def get_aesthetic_score(pil_image, clip_model, aesthetic_model, normalize, device):
    # ... (code inchangé) ...
    try:
        img = pil_image.convert('RGB')
        img = TF.resize(img, 224, transforms.InterpolationMode.LANCZOS)
        img = TF.center_crop(img, (224, 224))
        img = TF.to_tensor(img).to(device)
        img = normalize(img)
        img_batch = img[None, ...]
        with torch.no_grad():
            clip_image_embed = F.normalize(
                clip_model.encode_image(img_batch).float(),
                dim=-1
            )
            score = aesthetic_model(clip_image_embed)
        return score.item()
    except Exception as e:
        print(f"Erreur pendant le scoring d'une image: {e}")
        return 0.0


def _run_simulated_classification(base64_images_list):
    # ... (code inchangé) ...
    print("--- ATTENTION : Utilisation du CLASSEMENT SIMULÉ (Fallback) ---")
    scored_images = []
    for img_b64 in base64_images_list:
        score = random.uniform(0.1, 1.0)
        scored_images.append((img_b64, score))
    scored_images.sort(key=lambda x: x[1], reverse=True)
    if scored_images:
        print(f"Classement (simulé) terminé. Meilleur score: {scored_images[0][1]:.2f}")
    return scored_images


def classify_and_sort_images(base64_images_list):
    # ... (code inchangé) ...
    clip_model, aesthetic_model, normalize, device = load_scoring_models()
    if not all([clip_model, aesthetic_model, normalize, device]):
        return _run_simulated_classification(base64_images_list)
    print(f"--- Classement réel (Aesthetic Model) de {len(base64_images_list)} images... ---")
    scored_images = []
    for img_b64 in base64_images_list:
        try:
            image_bytes = base64.b64decode(img_b64)
            pil_image = Image.open(io.BytesIO(image_bytes))
            score = get_aesthetic_score(pil_image, clip_model, aesthetic_model, normalize, device)
            scored_images.append((img_b64, score))
        except Exception as e:
            print(f"Erreur décodage/scoring image: {e}. Score de 0 attribué.")
            scored_images.append((img_b64, 0.0))
    scored_images.sort(key=lambda x: x[1], reverse=True)
    if scored_images:
        print(f"Classement (réel) terminé. Meilleur score: {scored_images[0][1]:.4f}")
    else:
        print("Classement (réel) terminé. Aucune image à classer.")
    return scored_images


# --- FIN BLOC Galerie et Classement (INCHANGÉ) ---


# --- BLOC Chargement Pipeline Inpainting (INCHANGÉ) ---
def load_inpainting_pipeline():
    # ... (code inchangé) ...
    if 'pipe_inpainting' in pipeline_cache:
        return pipeline_cache['pipe_inpainting']
    try:
        print("Chargement du pipeline Inpainting (une seule fois)...")
        pipeline_base = get_lcm_model_pipeline()
        components = pipeline_base.components
        inpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")
        pipeline_cache['pipe_inpainting'] = inpainting_pipeline
        print("Pipeline Inpainting chargé et mis en cache.")
        return inpainting_pipeline
    except Exception as e:
        print(f"Erreur lors du chargement du pipeline inpainting : {e}")
        return None


# --- FIN BLOC ---


# --- AJOUT : FONCTION HELPER POUR LE PROGRÈS ---
def make_callback(total_steps, progress_start=0, progress_end=100):
    """Crée une fonction de callback pour les pipelines diffusers."""

    def callback(step, timestep, latents):
        global current_progress
        # Calcule le progrès de progress_start à progress_end
        percentage = (step / total_steps)
        current_progress = int(progress_start + (progress_end - progress_start) * percentage)
        print(f"Progrès Callback: {current_progress}% (Étape {step}/{total_steps})")

    return callback


# --- FIN AJOUT ---


@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def generate_text_to_image_interpolation():
    # ... (code inchangé) ...
    # NOTE : Vous devriez aussi implémenter la mise à jour de 'current_progress' ici
    # ...
    pass  # Le reste de votre fonction est inchangée


@app.route('/generate/text_to_image', methods=['POST'])
def handle_text_to_image():
    # --- RÉÉCRITURE COMPLÈTE DE LA FONCTION ---
    global current_progress
    current_progress = 0

    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')

    if not prompt_recu:
        return jsonify({"error": "Le 'prompt' est manquant dans la requête"}), 400

    # 1. Construire le prompt final
    final_prompt = prompt_recu
    if style_recu and style_recu in consts.STYLES:
        style_prompt = consts.STYLES[style_recu]
        final_prompt = f"{prompt_recu}, {style_prompt}"

    print(f"--- Requête Txt2Img reçue ---")
    print(f"Prompt final: {final_prompt}")

    # 2. Configurer le pipeline (SANS LORA)
    model = LCMTextToImage()
    settings = LCMDiffusionSetting(
        prompt=final_prompt,
        negative_prompt="bad quality, worst quality, blurry",
        use_lcm_lora=False,  # Important
        inference_steps=1,  # Rapide
        image_width=512,
        image_height=512,
        guidance_scale=0.5,
        diffusion_task=DiffusionTask.text_to_image.value,
    )

    print("Configuration du pipeline Txt2Img...")
    model.init(lcm_diffusion_setting=settings)

    current_progress = 10  # Prêt à générer

    # 3. Boucle de génération
    base64_images_list = []
    num_images_to_generate = 4  # <--- CORRIGE LE PROBLÈME DES 8 IMAGES
    print(f"Génération de {num_images_to_generate} images Txt2Img...")

    for i in range(num_images_to_generate):
        print(f"Génération image {i + 1}/{num_images_to_generate}...")

        images = model.generate(lcm_diffusion_setting=settings)
        generated_image = images[0]

        buffer = io.BytesIO()
        generated_image.save(buffer, format="PNG")
        generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        base64_images_list.append(generated_image_b64)

        # --- CORRIGE LE PROBLÈME DE LA BARRE DE PROGRÈS ---
        # 10% (init) + (i+1)/4 * 80% (génération)
        current_progress = 10 + int(((i + 1) / num_images_to_generate) * 80)
        print(f"Progrès: {current_progress}%")

    print("Génération Txt2Img terminée. Classement...")

    current_progress = 95  # Classement

    sorted_scored_images = classify_and_sort_images(base64_images_list)
    gallery_images.extend(sorted_scored_images)
    best_image_b64 = sorted_scored_images[0][0]

    current_progress = 100  # Terminé

    return jsonify({
        "generated_image": best_image_b64
    })
    # --- FIN DE LA RÉÉCRITURE ---


@app.route("/generate/inpainting", methods=["POST"])
def inpainting():
    # --- MODIFICATION DE LA FONCTION ---
    global current_progress
    current_progress = 0

    try:
        pipe_inpainting = load_inpainting_pipeline()
        if pipe_inpainting is None:
            return jsonify({"error": "Échec du chargement du modèle inpainting"}), 500

        data = request.get_json()
        prompt = data.get("prompt", "")
        style = data.get("style", "")
        image_base64 = data.get("image_base64", None)
        # ... (code de gestion image_base64, mask_data, mask_prompt inchangé) ...
        if not image_base64:
            return jsonify({"error": "No base64 image provided"}), 400
        image_bytes = base64.b64decode(image_base64)
        init_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        mask_image = None
        mask_data = data.get("mask_data", None)
        if mask_data:
            mask_bytes = base64.b64decode(mask_data)
            mask_image = Image.open(io.BytesIO(mask_bytes)).convert("L")
            mask_image = Image.eval(mask_image, lambda x: 255 - x)
        mask_prompt = data.get("mask_prompt", None)
        if mask_prompt and not mask_image:
            mask_image = generate_mask_from_prompt(mask_prompt, init_image.size)
        if mask_image is None:
            return jsonify({"error": "Mask could not be created or found."}), 400

        # --- REMPLACEMENT de generate_inpainted_image ---

        # 1. Construire le prompt final
        final_prompt = prompt
        if style and style in consts.STYLES:
            style_prompt = consts.STYLES[style]
            final_prompt = f"{prompt}, {style_prompt}"

        print(f"--- Requête Inpainting reçue ---")
        print(f"Prompt final: {final_prompt}")

        num_images_to_generate = 4
        num_inference_steps = 4  # Doit être bas pour LCM

        base64_images_list = []

        current_progress = 10  # Prêt à générer

        for i in range(num_images_to_generate):
            print(f"Génération inpainting {i + 1}/{num_images_to_generate}...")

            # Calcule la plage de progrès pour cette image (ex: 10-30, 30-50, etc.)
            # sur 80% du total
            prog_start = 10 + int((i / num_images_to_generate) * 80)
            prog_end = 10 + int(((i + 1) / num_images_to_generate) * 80)

            callback_fn = make_callback(num_inference_steps, prog_start, prog_end)

            # Générer UNE image
            image = pipe_inpainting(
                prompt=final_prompt,
                image=init_image.resize((512, 512)),
                mask_image=mask_image.resize((512, 512)),
                num_images_per_prompt=1,  # Important: 1 à la fois
                num_inference_steps=num_inference_steps,
                guidance_scale=1.0,  # Faible pour LCM
                callback=callback_fn,
                callback_steps=1
            ).images[0]

            # Convertir en base64
            buffered_output = io.BytesIO()
            image.save(buffered_output, format="PNG")
            generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
            base64_images_list.append(generated_base64)

            current_progress = prog_end  # S'assurer qu'on atteint la fin

        # --- FIN REMPLACEMENT ---

        print("Génération Inpainting terminée. Classement...")
        current_progress = 95

        sorted_scored_images = classify_and_sort_images(base64_images_list)

        current_progress = 98

        gallery_images.extend(sorted_scored_images)
        best_image_b64 = sorted_scored_images[0][0]

        mask_base64 = None
        if mask_image:
            buffered_mask = io.BytesIO()
            mask_image.save(buffered_mask, format="PNG")
            mask_base64 = base64.b64encode(buffered_mask.getvalue()).decode("utf-8")

        current_progress = 100

        return jsonify({
            "generated_image": best_image_b64,
            "mask_image": mask_base64
        })
    except Exception as e:
        current_progress = 0  # Reset en cas d'erreur
        print("Erreur inpainting :", e)
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


def generate_mask_from_prompt(mask_prompt, image_size):
    # ... (code inchangé) ...
    mask = Image.new("L", image_size, color="black")
    draw = ImageDraw.Draw(mask)
    w, h = image_size
    draw.rectangle((w // 4, h // 4, 3 * w // 4, 3 * h // 4), fill="white")
    return mask


@app.route('/generate/image_to_image', methods=['POST'])
def handle_image_to_image():
    # --- RÉÉCRITURE COMPLÈTE DE LA FONCTION ---
    global current_progress
    current_progress = 0

    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    image_b64_recu = data.get('image_base64')

    if not all([prompt_recu, image_b64_recu]):  # Style est optionnel
        return jsonify({"error": "Données manquantes (prompt ou image)"}), 400

    # 1. Décoder l'image
    try:
        image_bytes = base64.b64decode(image_b64_recu)
        init_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        current_progress = 0
        return jsonify({"error": f"Erreur décodage image: {e}"}), 400

    # 2. Construire le prompt final
    final_prompt = prompt_recu
    if style_recu and style_recu in consts.STYLES:
        style_prompt = consts.STYLES[style_recu]
        final_prompt = f"{prompt_recu}, {style_prompt}"

    print(f"--- Requête Img2Img reçue ---")
    print(f"Prompt final: {final_prompt}")

    # 3. Configurer le pipeline
    model = LCMTextToImage()
    settings = LCMDiffusionSetting(
        prompt=final_prompt,
        negative_prompt="bad quality, worst quality, blurry",
        use_lcm_lora=False,
        init_image=init_image,  # <-- AJOUT
        strength=0.6,  # Force par défaut pour img2img
        inference_steps=4,
        image_width=512,
        image_height=512,
        guidance_scale=0.0,
        diffusion_task=DiffusionTask.image_to_image.value,  # <-- CHANGEMENT
    )

    print("Configuration du pipeline Img2Img...")
    model.init(lcm_diffusion_setting=settings)

    current_progress = 10  # Prêt à générer

    # 4. Boucle de génération
    base64_images_list = []
    num_images_to_generate = 4  # <--- CORRIGE LE PROBLÈME DES 8 IMAGES
    print(f"Génération de {num_images_to_generate} images Img2Img...")

    for i in range(num_images_to_generate):
        print(f"Génération image {i + 1}/{num_images_to_generate}...")

        images = model.generate(lcm_diffusion_setting=settings)
        generated_image = images[0]

        buffer = io.BytesIO()
        generated_image.save(buffer, format="PNG")
        generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        base64_images_list.append(generated_image_b64)

        # --- CORRIGE LE PROBLÈME DE LA BARRE DE PROGRÈS ---
        current_progress = 10 + int(((i + 1) / num_images_to_generate) * 80)
        print(f"Progrès: {current_progress}%")

    print("Génération Img2Img terminée. Classement...")
    current_progress = 95

    sorted_scored_images = classify_and_sort_images(base64_images_list)
    gallery_images.extend(sorted_scored_images)
    best_image_b64 = sorted_scored_images[0][0]

    current_progress = 100

    return jsonify({
        "generated_image": best_image_b64
    })
    # --- FIN DE LA RÉÉCRITURE ---


def load_pipeline():
    # ... (code inchangé pour AnimateLCM) ...
    if 'pipe_animate' in pipeline_cache:
        return pipeline_cache['pipe_animate']
    try:
        device = "cuda"
        dtype = torch.float16
        adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM", torch_dtype=dtype)
        pipe_animate = AnimateDiffPipeline.from_pretrained(
            "emilianJR/epiCRealism",
            motion_adapter=adapter,
            torch_dtype=dtype
        )
        pipe_animate.scheduler = LCMScheduler.from_config(pipe_animate.scheduler.config, beta_schedule="linear")
        pipe_animate.load_lora_weights("wangfuyun/AnimateLCM",
                                       weight_name="AnimateLCM_sd15_t2v_lora.safetensors",
                                       adapter_name="lcm-lora")
        pipe_animate.set_adapters(["lcm-lora"], [0.8])
        pipe_animate.enable_vae_slicing()
        pipe_animate.enable_model_cpu_offload()
        pipeline_cache['pipe_animate'] = pipe_animate
        print(f"Pipeline AnimateDiff chargé sur {device} avec offload CPU activé.")
        return pipe_animate
    except Exception as e:
        print(f"Erreur lors du chargement du pipeline : {e}")
        return None


@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_text_to_image_lora():
    # --- CETTE FONCTION EST DÉJÀ CORRECTE (INCHANGÉE) ---
    global current_progress
    current_progress = 0
    lora_temp_path = f"temp_lora_{uuid.uuid4()}.safetensors"
    model = LCMTextToImage()
    try:
        data = request.get_json()
        if not data:
            return jsonify(error="Aucune donnée JSON reçue"), 400
        safetensors_b64 = data.get('safetensors')
        prompt = data.get('prompt')
        style_key = data.get('style')
        if not all([safetensors_b64, prompt]):
            return jsonify(error="Champs manquants: 'safetensors' ou 'prompt' requis"), 400
        final_prompt = prompt
        if style_key and style_key in consts.STYLES:
            style_prompt = consts.STYLES[style_key]
            final_prompt = f"{prompt}, {style_prompt}"
        print(f"--- Requête LoRA reçue ---")
        print(f"Prompt final: {final_prompt}")
        try:
            safetensors_data = base64.b64decode(safetensors_b64)
            with open(lora_temp_path, "wb") as f:
                f.write(safetensors_data)
            print(f"Fichier LoRA sauvegardé temporairement: {lora_temp_path}")
        except Exception as e:
            print(f"Erreur décodage/sauvegarde LoRA: {str(e)}")
            return jsonify(error=f"Erreur lors du décodage/sauvegarde du fichier LoRA: {str(e)}"), 400
        lora_config = LCMLora(
            base_model_id="Lykon/dreamshaper-8",
            lcm_lora_id=lora_temp_path
        )
        settings = LCMDiffusionSetting(
            prompt=final_prompt,
            negative_prompt="bad quality, worst quality, blurry",
            use_lcm_lora=True,
            lcm_lora=lora_config,
            inference_steps=1,
            image_width=512,
            image_height=512,
            guidance_scale=0.5,
            diffusion_task=DiffusionTask.text_to_image.value,
        )
        print("Configuration du pipeline LoRA...")
        model.init(lcm_diffusion_setting=settings)
        base64_images_list = []
        num_images_to_generate = 4
        print(f"Génération de {num_images_to_generate} images LoRA (une par une)...")
        current_progress = 10
        for i in range(num_images_to_generate):
            print(f"Génération image LoRA {i + 1}/{num_images_to_generate}...")
            images = model.generate(lcm_diffusion_setting=settings)
            generated_image = images[0]
            buffer = io.BytesIO()
            generated_image.save(buffer, format="PNG")
            generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            base64_images_list.append(generated_image_b64)
            current_progress = 10 + int(((i + 1) / num_images_to_generate) * 80)
            print(f"Progrès: {current_progress}%")
        print("Génération LoRA terminée. Classement...")
        current_progress = 95
        sorted_scored_images = classify_and_sort_images(base64_images_list)
        gallery_images.extend(sorted_scored_images)
        best_image_b64 = sorted_scored_images[0][0]
        current_progress = 100
        return jsonify(generated_image=best_image_b64)
    except Exception as e:
        current_progress = 0
        print(f"Erreur majeure dans /generate/text_to_image_lora: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify(error=str(e)), 500
    finally:
        if os.path.exists(lora_temp_path):
            try:
                os.remove(lora_temp_path)
                print(f"Fichier LoRA temporaire supprimé: {lora_temp_path}")
            except Exception as e:
                print(f"Erreur lors de la suppression du fichier temp: {e}")


@app.route('/generate/text_to_animation', methods=['POST'])
def text_to_animation():
    # --- MODIFICATION POUR UTILISER make_callback ---
    global current_progress
    current_progress = 0

    data = request.json
    print(data)
    prompt = data.get('prompt', '')
    style = data.get('style', '')
    pipe_animate = load_pipeline()
    if style != '':
        prompt = f"{prompt}, {consts.STYLES.get(style, '')}"
    print(prompt)

    num_steps = 6  # Doit correspondre à num_inference_steps

    # Utilise le callback sur 90% de la barre
    callback_fn = make_callback(total_steps=num_steps, progress_start=5, progress_end=95)

    output = pipe_animate(
        prompt=prompt,
        negative_prompt="bad quality, worse quality, low resolution",
        num_frames=16,
        guidance_scale=2.0,
        num_inference_steps=num_steps,  # Utiliser la variable
        generator=torch.Generator("cuda").manual_seed(0),

        callback=callback_fn,  # Passer le callback
        callback_steps=1  # L'appeler à chaque étape
    )
    frames = output.frames[0]

    current_progress = 98  # Sauvegarde du GIF

    safe_prompt = ''.join(c if c.isalnum() else '_' for c in prompt)[:50]
    file_name = f"animatelcm_{safe_prompt}.gif"
    out_path = os.path.join(OUTPUT_DIR, file_name)
    export_to_gif(frames, out_path)
    generated_video_url = f"http://127.0.0.1:5005/{out_path}"

    current_progress = 100  # Terminé

    return jsonify({
        "generated_video": generated_video_url
    })
    # --- FIN MODIFICATION ---


@app.route('/static/outputs/<path:filename>')
def serve_generated_video(filename):
    # ... (code inchangé) ...
    file_path = os.path.join(OUTPUT_DIR, filename)
    if filename.endswith('.gif'):
        return send_file(file_path, mimetype='image/gif')
    return send_file(file_path, mimetype='video/mp4')


@app.route('/generate/get_progress', methods=['OPTIONS', 'POST', 'GET'])
def get_progress():
    # --- MODIFIÉ POUR UN MEILLEUR STATUT ---
    global current_progress
    if request.method == 'OPTIONS':
        return jsonify(success=True), 200

    status = "running"
    progress_to_return = current_progress

    if progress_to_return >= 100:
        status = "complete"
        progress_to_return = 100  # Plafonner à 100
    elif progress_to_return <= 0:
        status = "idle"
        progress_to_return = 0  # Plancher à 0

    return jsonify(progress_value=progress_to_return, status=status)
    # --- FIN MODIFICATION ---


@app.route('/gallery/all_images', methods=['GET'])
def get_all_images():
    # ... (code inchangé) ...
    try:
        sorted_gallery = sorted(gallery_images, key=lambda x: x[1], reverse=False)
        images_to_display = [img_b64 for img_b64, score in sorted_gallery]
        return jsonify({"images": images_to_display})
    except Exception as e:
        print(f"Erreur lors de la récupération de la galerie: {e}")
        return jsonify(error=str(e)), 500


if __name__ == '__main__':
    # Le 'threaded=True' est crucial
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False, threaded=True)