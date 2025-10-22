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

# On tente d'importer les modules requis pour le scoring
# L'utilisateur doit s'assurer que CLIP.py et simulacra_fit_linear_model.py
# sont accessibles (par ex. dans le même dossier ou via PYTHONPATH)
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

from diffusers import StableDiffusionInpaintPipeline  # Ajouté
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline  # Ajouté

from src.components.dream_scene_function.dream_scene_with_mask import generate_inpainted_image

import src.user_consts as consts
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from components.dream_scene_function.dream_scene_txt_two_image import dream_scene_txt_two_image
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from src.components.dream_scene_function import dream_scene_inter_pos_neg
from src.components.dream_scene_function import dream_scene_img_two_image
from src.components.dream_scene_function import dream_scene_inter_one_prompt
from src.components.dream_scene_function import dream_scene_interpolation_two_prompt
from src.user_consts import STYLES

app = Flask(__name__)
CORS(app)

pipeline_cache = {}

OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

current_progress = 0

# --- BLOC Galerie et Classement (MODIFIÉ) ---

gallery_images = []
MODEL_AESTHETIC_PATH = "models/sac_public_2022_06_29_vit_b_16_linear.pth"


def load_scoring_models():
    """Charge les modèles CLIP et Aesthetic (une seule fois)."""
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
        # clip.load retourne (modèle, preprocess)
        clip_model, _ = clip.load(clip_model_name, jit=False, device=device)
        clip_model.eval().requires_grad_(False)

        normalize = transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                                         std=[0.26862954, 0.26130258, 0.27577711])

        # 512 est la dimension d'embedding pour ViT-B/16 CLIP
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
    """Calcule le score esthétique pour une image PIL."""
    try:
        # Prétraitement de l'image
        img = pil_image.convert('RGB')
        img = TF.resize(img, 224, transforms.InterpolationMode.LANCZOS)
        img = TF.center_crop(img, (224, 224))
        img = TF.to_tensor(img).to(device)
        img = normalize(img)

        # Ajout de la dimension batch
        img_batch = img[None, ...]

        # Calcul de l'embedding CLIP
        with torch.no_grad():
            clip_image_embed = F.normalize(
                clip_model.encode_image(img_batch).float(),
                dim=-1
            )

            # Prédiction du score
            score = aesthetic_model(clip_image_embed)

        return score.item()
    except Exception as e:
        print(f"Erreur pendant le scoring d'une image: {e}")
        return 0.0  # Retourne un score bas en cas d'erreur


def _run_simulated_classification(base64_images_list):
    """Fallback : Utilise le classement aléatoire simulé."""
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
    """
    Classe les images en base64 en utilisant le modèle esthétique CLIP.
    Utilise un fallback simulé si les modèles ne sont pas disponibles.
    """

    # Tentative de chargement des modèles (ou récupération du cache)
    clip_model, aesthetic_model, normalize, device = load_scoring_models()

    # Si les modèles ne sont pas chargés (erreur, imports manquants...)
    if not all([clip_model, aesthetic_model, normalize, device]):
        return _run_simulated_classification(base64_images_list)

    print(f"--- Classement réel (Aesthetic Model) de {len(base64_images_list)} images... ---")
    scored_images = []

    for img_b64 in base64_images_list:
        try:
            # 1. Décoder base64 en PIL Image
            image_bytes = base64.b64decode(img_b64)
            pil_image = Image.open(io.BytesIO(image_bytes))

            # 2. Obtenir le score
            score = get_aesthetic_score(pil_image, clip_model, aesthetic_model, normalize, device)

            # 3. Stocker (image_base64, score)
            scored_images.append((img_b64, score))

        except Exception as e:
            print(f"Erreur décodage/scoring image: {e}. Score de 0 attribué.")
            scored_images.append((img_b64, 0.0))  # Score bas si erreur

    # 4. Trier par score (du plus haut au plus bas)
    scored_images.sort(key=lambda x: x[1], reverse=True)

    if scored_images:
        print(f"Classement (réel) terminé. Meilleur score: {scored_images[0][1]:.4f}")
    else:
        print("Classement (réel) terminé. Aucune image à classer.")

    return scored_images


# --- FIN BLOC Galerie et Classement ---


# --- BLOC Chargement Pipeline Inpainting (INCHANGÉ) ---
def load_inpainting_pipeline():
    """Charge et configure le pipeline Inpainting sur le CPU."""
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


@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def generate_text_to_image_interpolation():
    # ... (code inchangé) ...
    data = request.get_json(force=True)
    prompt = data.get("prompt", "")
    style = data.get("style", "")
    interpolation_option = data.get("interpolation_option", "pos_neg")
    safe_prompt = ''.join(c if c.isalnum() else '_' for c in prompt)[:50]
    if style in STYLES:
        style = STYLES[style]
    else:
        style = ""
    if style:
        prompt = f"{prompt}, {style}"
    if interpolation_option == "pos_neg":
        fn = dream_scene_inter_pos_neg
        prefix = "video_pos_neg"
    elif interpolation_option == "single_prompt":
        fn = dream_scene_inter_one_prompt
        prefix = "video_one_prompt"
    elif interpolation_option == "double_prompt":
        fn = dream_scene_interpolation_two_prompt
        prefix = "video_two_prompt"
    else:
        return jsonify(error=f"Option '{interpolation_option}' non encore supportée."), 400
    filename = f"{prefix}_{safe_prompt}.mp4"
    out_path = os.path.join(OUTPUT_DIR, filename)
    print(prompt)
    scene = {"start": 0, "end": 5, "text": f"{prompt}"}
    print(f"Génération vidéo {filename} pour prompt '{prompt}' ({style})")
    try:
        fn(0, scene, out_path)
    except Exception as e:
        print("Erreur:", e)
        return jsonify(error=str(e)), 500
    generated_video_url = f"http://127.0.0.1:5005/{out_path}"
    return jsonify({
        "message": "Génération terminée.",
        "generated_video": generated_video_url
    })


@app.route('/generate/text_to_image', methods=['POST'])
def handle_text_to_image():
    # ... (code inchangé) ...
    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    if not prompt_recu:
        return jsonify({"error": "Le 'prompt' est manquant dans la requête"}), 400
    images_en_base64_liste = dream_scene_txt_two_image(prompt_recu, style_recu)
    if not images_en_base64_liste or len(images_en_base64_liste) == 0:
        return jsonify({"error": "Erreur interne lors de la génération des images"}), 500
    sorted_scored_images = classify_and_sort_images(images_en_base64_liste)
    gallery_images.extend(sorted_scored_images)
    best_image_b64 = sorted_scored_images[0][0]
    return jsonify({
        "generated_image": best_image_b64
    })


@app.route("/generate/inpainting", methods=["POST"])
def inpainting():
    # ... (code inchangé) ...
    try:
        pipe_inpainting = load_inpainting_pipeline()
        if pipe_inpainting is None:
            return jsonify({"error": "Échec du chargement du modèle inpainting"}), 500

        data = request.get_json()
        prompt = data.get("prompt", "")
        style = data.get("style", "")
        image_base64 = data.get("image_base64", None)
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

        inpainted_images_list = generate_inpainted_image(
            prompt,
            init_image,
            mask_image,
            style,
            pipe_inpainting
        )

        if not inpainted_images_list or len(inpainted_images_list) == 0:
            return jsonify({"error": "Erreur interne lors de la génération inpainting"}), 500

        base64_images_list = []
        output_dir = 'static/outputs'
        os.makedirs(output_dir, exist_ok=True)

        print(f"Conversion de {len(inpainted_images_list)} images inpainting en base64...")
        for img_pil in inpainted_images_list:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"inpainted_{timestamp}_{uuid.uuid4().hex[:6]}.png"
                output_path = os.path.join(output_dir, filename)
                img_pil.save(output_path)

                buffered_output = io.BytesIO()
                img_pil.save(buffered_output, format="PNG")
                generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
                base64_images_list.append(generated_base64)
            except Exception as e:
                print(f"Erreur conversion/sauvegarde image inpainting: {e}")

        if not base64_images_list:
            return jsonify({"error": "Erreur lors de la conversion des images inpainting"}), 500

        sorted_scored_images = classify_and_sort_images(base64_images_list)
        gallery_images.extend(sorted_scored_images)
        best_image_b64 = sorted_scored_images[0][0]

        mask_base64 = None
        if mask_image:
            buffered_mask = io.BytesIO()
            mask_image.save(buffered_mask, format="PNG")
            mask_base64 = base64.b64encode(buffered_mask.getvalue()).decode("utf-8")

        return jsonify({
            "generated_image": best_image_b64,
            "mask_image": mask_base64
        })
    except Exception as e:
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
    # ... (code inchangé) ...
    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    image_b64_recu = data.get('image_base64')
    if not all([prompt_recu, style_recu, image_b64_recu]):
        return jsonify({"error": "Données manquantes (prompt, style ou image)"}), 400
    images_en_base64_liste = dream_scene_img_two_image(
        prompt=prompt_recu,
        style_key=style_recu,
        image_base64=image_b64_recu
    )
    if not images_en_base64_liste or len(images_en_base64_liste) == 0:
        return jsonify({"error": "Erreur interne lors de la génération des images img2img"}), 500
    sorted_scored_images = classify_and_sort_images(images_en_base64_liste)
    gallery_images.extend(sorted_scored_images)
    best_image_b64 = sorted_scored_images[0][0]
    return jsonify({
        "generated_image": best_image_b64
    })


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
    """
    Point de terminaison API pour la génération text2image avec un LoRA personnalisé.
    MODIFIÉ pour générer 4 images, classer, et stocker.
    """
    lora_temp_path = f"temp_lora_{uuid.uuid4()}.safetensors"
    model = LCMTextToImage()
    # model.init() # <-- On init après la config

    try:
        # 1. Récupérer les données JSON (inchangé)
        data = request.get_json()
        if not data:
            return jsonify(error="Aucune donnée JSON reçue"), 400

        safetensors_b64 = data.get('safetensors')
        prompt = data.get('prompt')
        style_key = data.get('style')

        # 2. Valider les entrées (inchangé)
        if not all([safetensors_b64, prompt]):
            return jsonify(error="Champs manquants: 'safetensors' ou 'prompt' requis"), 400

        # 3. Construire le prompt final (inchangé)
        final_prompt = prompt
        if style_key and style_key in consts.STYLES:
            style_prompt = consts.STYLES[style_key]
            final_prompt = f"{prompt}, {style_prompt}"

        print(f"--- Requête LoRA reçue ---")
        print(f"Prompt final: {final_prompt}")

        # 4. Décoder et sauvegarder le fichier LoRA (inchangé)
        try:
            safetensors_data = base64.b64decode(safetensors_b64)
            with open(lora_temp_path, "wb") as f:
                f.write(safetensors_data)
            print(f"Fichier LoRA sauvegardé temporairement: {lora_temp_path}")
        except Exception as e:
            print(f"Erreur décodage/sauvegarde LoRA: {str(e)}")
            return jsonify(error=f"Erreur lors du décodage/sauvegarde du fichier LoRA: {str(e)}"), 400

        # 5. Configurer le pipeline (inchangé)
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
            # PAS de num_images_per_prompt=4 !
        )

        print("Configuration du pipeline LoRA...")
        model.init(lcm_diffusion_setting=settings)

        # --- DÉBUT DE LA MODIFICATION (inchangé) ---

        # 6. Boucle de génération
        base64_images_list = []
        num_images_to_generate = 4
        print(f"Génération de {num_images_to_generate} images LoRA (une par une)...")

        for i in range(num_images_to_generate):
            print(f"Génération image LoRA {i + 1}/{num_images_to_generate}...")

            # 6a. Générer une image
            images = model.generate(lcm_diffusion_setting=settings)
            generated_image = images[0]  # Récupère la première image (type PIL.Image)

            # 6b. Convertir l'image (format PIL) en chaîne base64
            buffer = io.BytesIO()
            generated_image.save(buffer, format="PNG")
            generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            base64_images_list.append(generated_image_b64)

        print("Génération LoRA terminée. Classement...")

        # 7. Classer les images (MAINTENANT RÉEL)
        sorted_scored_images = classify_and_sort_images(base64_images_list)

        # 8. Ajouter à la galerie
        gallery_images.extend(sorted_scored_images)

        # 9. Sélectionner la meilleure image
        best_image_b64 = sorted_scored_images[0][0]

        # 10. Renvoyer l'image générée au client
        return jsonify(generated_image=best_image_b64)

        # --- FIN DE LA MODIFICATION ---

    except Exception as e:
        print(f"Erreur majeure dans /generate/text_to_image_lora: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify(error=str(e)), 500

    finally:
        # Bloc de nettoyage (inchangé)
        if os.path.exists(lora_temp_path):
            try:
                os.remove(lora_temp_path)
                print(f"Fichier LoRA temporaire supprimé: {lora_temp_path}")
            except Exception as e:
                print(f"Erreur lors de la suppression du fichier temp: {e}")


@app.route('/generate/text_to_animation', methods=['POST'])
def text_to_animation():
    # ... (code inchangé) ...
    data = request.json
    print(data)
    prompt = data.get('prompt', '')
    style = data.get('style', '')
    pipe_animate = load_pipeline()
    if style != '':
        prompt = f"{prompt}, {consts.STYLES.get(style, '')}"
    print(prompt)
    output = pipe_animate(
        prompt=prompt,
        negative_prompt="bad quality, worse quality, low resolution",
        num_frames=16,
        guidance_scale=2.0,
        num_inference_steps=6,
        generator=torch.Generator("cuda").manual_seed(0),
    )
    frames = output.frames[0]
    safe_prompt = ''.join(c if c.isalnum() else '_' for c in prompt)[:50]
    file_name = f"animatelcm_{safe_prompt}.gif"
    out_path = os.path.join(OUTPUT_DIR, file_name)
    export_to_gif(frames, out_path)
    generated_video_url = f"http://127.0.0.1:5005/{out_path}"
    return jsonify({
        "generated_video": generated_video_url
    })


@app.route('/static/outputs/<path:filename>')
def serve_generated_video(filename):
    # ... (code inchangé) ...
    file_path = os.path.join(OUTPUT_DIR, filename)
    if filename.endswith('.gif'):
        return send_file(file_path, mimetype='image/gif')
    return send_file(file_path, mimetype='video/mp4')


@app.route('/generate/get_progress', methods=['OPTIONS', 'POST', 'GET'])
def get_progress():
    # ... (code inchangé) ...
    if request.method == 'OPTIONS':
        return jsonify(success=True), 200
    return jsonify(progress_value=50, status="running")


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
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)