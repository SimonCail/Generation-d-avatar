import math

import numpy as np
from PIL import Image, ImageDraw
from datetime import datetime
import base64
import io
import os
import torch
from diskcache import Cache

from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif

from src.components.add_metadata import ajouter_metadonnee
from src.components.add_watermark import ajouter_filigrane_gif
from src.components.dream_scene_function.dream_scene_with_mask import generate_inpainted_image

import src.user_consts as consts
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from components.dream_scene_function.dream_scene_txt_two_image import dream_scene_txt_two_image
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from src.components.dream_scene_function import dream_scene_inter_pos_neg, dream_scene_img_two_image
from src.components.dream_scene_function import dream_scene_inter_one_prompt
from src.components.dream_scene_function import dream_scene_interpolation_two_prompt
from src.user_consts import STYLES

app = Flask(__name__)
CORS(app)  

pipeline_cache = {}

OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

current_progress = 0
cuda_is_available = torch.cuda.is_available()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Chemin du cache (même que celui utilisé ailleurs)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "static", "cache")

# On crée le dossier si besoin
os.makedirs(CACHE_DIR, exist_ok=True)

# On ouvre le cache DiskCache
cache = Cache(CACHE_DIR)

# on vide tout le cache au lancement
try:
    cache.clear()
    print(f"[DISKCACHE] Cache vidé au démarrage ({CACHE_DIR})")
except Exception as e:
    print(f"[DISKCACHE] Erreur lors du vidage du cache : {e}")

cache.close()

@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def generate_text_to_image_interpolation():
    # récupère le JSON envoyé par ton front
    data = request.get_json(force=True)
    prompt = data.get("prompt", "")
    style = data.get("style", "")
    interpolation_option = data.get("interpolation_option", "pos_neg")

    # On rend le prompt "sûr" pour le nom de fichier
    safe_prompt = ''.join(c if c.isalnum() else '_' for c in prompt)[:50]

    # find le style en fonction du style choisi
    if style in STYLES:
        style = STYLES[style]
    else:
        style = ""

    # Je rajoute le style au prompt
    if style:
        prompt = f"{prompt}, {style}"

    # Sélection de la bonne méthode selon l'option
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

    # Fichier de sortie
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
    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')

    if not prompt_recu:
        return jsonify({"error": "Le 'prompt' est manquant dans la requête"}), 400

    image_en_base64 = dream_scene_txt_two_image(prompt_recu, style_recu)
    if image_en_base64 is None:
        return jsonify({"error": "Erreur interne lors de la génération de l'image"}), 500
    return jsonify({
        "generated_image": image_en_base64
    })


@app.route('/generate/avatar', methods=['POST'])
def handle_avatar_generation():
    try:
        data = request.json
        prompt_recu = data.get('prompt')
        style_recu = data.get('style')

        if not prompt_recu:
            return jsonify({"error": "Le 'prompt' est manquant"}), 400

        print("--- Lancement de la génération de 3 avatars ---")
        print(f"Prompt de base : {prompt_recu}")

        avatars_base64 = []
        for i in range(3):
            print(f"Génération de l'avatar n°{i + 1}...")
            image_en_base64 = dream_scene_txt_two_image(prompt_recu, style_recu)
            if image_en_base64:
                avatars_base64.append(image_en_base64)

        print(f"-> {len(avatars_base64)} avatars générés avec succès.")

        if not avatars_base64:
            return jsonify({"error": "La génération d'image a échoué pour les 3 tentatives"}), 500

        return jsonify({
            "generated_avatars": avatars_base64
        })

    except Exception as e:
        print(f"ERREUR MAJEURE dans /generate/avatar : {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/generate/inpainting", methods=["POST"])
def inpainting():
    try:
        data = request.get_json()
        prompt = data.get("prompt", "")
        style = data.get("style", "")

        image_base64 = data.get("image_base64", None)
        if not image_base64:
            return jsonify({"error": "No base64 image provided"}), 400

        # --- Charger l'image initiale ---
        image_bytes = base64.b64decode(image_base64)
        init_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        mask_image = None
        mask_data = data.get("mask_data", None)
        mask_prompt = data.get("mask_prompt", None)

        # === Cas 1 : masque dessiné (rouge sur le canvas) ===
        if mask_data:
            print("--- Mode: Masque dessiné (rouge) ---")
            mask_bytes = base64.b64decode(mask_data)
            mask_pil_rgb = Image.open(io.BytesIO(mask_bytes)).convert("RGB")

            mask_array = np.array(mask_pil_rgb)
            red_channel = mask_array[:, :, 0]
            green_channel = mask_array[:, :, 1]
            blue_channel = mask_array[:, :, 2]

            # Détection des zones rouges
            is_red_mask = (red_channel > 200) & (green_channel < 50) & (blue_channel < 50)

            final_mask_array = np.zeros(red_channel.shape, dtype=np.uint8)
            final_mask_array[is_red_mask] = 255
            mask_image = Image.fromarray(final_mask_array, mode="L")

        # === Cas 2 : masque généré automatiquement via un prompt ===
        elif mask_prompt:
            print(f"--- Mode: Masque automatique via prompt: '{mask_prompt}' ---")
            mask_image = generate_mask_from_prompt(mask_prompt, init_image.size)

        # === Cas d'erreur : aucun masque trouvé ni généré ===
        if mask_image is None:
            return jsonify({"error": "Mask could not be created or found."}), 400

        inpainted = generate_inpainted_image(
            prompt=prompt,
            style_key=style,
            image_base=init_image,
            mask_base=mask_image,
        )

        # Sauvegarde du résultat
        output_dir = 'static/outputs'
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"inpainted_{timestamp}.png"
        output_path = os.path.join(output_dir, filename)

        inpainted.save(output_path)
        print(f"Image sauvegardée avec succès ici : {output_path}")

        print(f"✅ Image sauvegardée avec succès : {output_path}")

        # Conversion en base64 pour retour JSON
        buffered_output = io.BytesIO()
        inpainted.save(buffered_output, format="PNG")
        generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")

        mask_base64 = None
        if mask_image:
            buffered_mask = io.BytesIO()
            mask_image.save(buffered_mask, format="PNG")
            mask_base64 = base64.b64encode(buffered_mask.getvalue()).decode("utf-8")

        return jsonify({
            "generated_image": generated_base64,
            "mask_image": mask_base64
        })

    except Exception as e:
        print("Erreur inpainting :", e)
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


def generate_mask_from_prompt(mask_prompt, image_size):
    """
    Génère un masque carré BLANC centré couvrant environ 90% de l'image.
    IGNORE TOUJOURS le mask_prompt.
    """
    mask = Image.new("L", image_size, color="black")
    draw = ImageDraw.Draw(mask)
    w, h = image_size

    side_fraction = math.sqrt(0.9)

    margin_fraction = (1 - side_fraction) / 2

    start_x = int(w * margin_fraction)
    start_y = int(h * margin_fraction)
    end_x = w - start_x
    end_y = h - start_y

    print(f"    (Masque Carré ~90%) Dessin d'un grand rectangle blanc pour '{mask_prompt}'")
    draw.rectangle(
        (start_x, start_y, end_x, end_y),
        fill="white"
    )
    return mask

@app.route('/generate/image_to_image', methods=['POST'])
def handle_image_to_image():
    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    image_b64_recu = data.get('image_base64')

    if not all([prompt_recu, style_recu, image_b64_recu]):
        return jsonify({"error": "Données manquantes (prompt, style ou image)"}), 400
    image_en_base64 = dream_scene_img_two_image(
        prompt=prompt_recu,
        style_key=style_recu,
        image_base64=image_b64_recu
    )

    if image_en_base64 is None:
        return jsonify({"error": "Erreur interne"}), 500

    return jsonify({"generated_image": image_en_base64})


def load_pipeline():
    """Charge et configure le pipeline AnimateDiff sur le GPU."""
    if 'pipe_animate' in pipeline_cache:
        return pipeline_cache['pipe_animate']

    try:

        dtype = torch.float16 if cuda_is_available else torch.float32

        adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM", torch_dtype=dtype)
        pipe_animate = AnimateDiffPipeline.from_pretrained(
            "emilianJR/epiCRealism",
            motion_adapter=adapter,
            torch_dtype=dtype
        )
        pipe_animate.scheduler = LCMScheduler.from_config(pipe_animate.scheduler.config, beta_schedule="linear")

        # Chargement des poids LoRA
        pipe_animate.load_lora_weights("wangfuyun/AnimateLCM",
                                       weight_name="AnimateLCM_sd15_t2v_lora.safetensors",
                                       adapter_name="lcm-lora")
        pipe_animate.set_adapters(["lcm-lora"], [0.8])

        try:
            pipe_animate.enable_xformers_memory_efficient_attention()
        except Exception as e:
            print(f"Xformers non disponible : {e}")

        # Optimisations pour la mémoire (utilisent 'accelerate' - résout votre problème initial)
        pipe_animate.enable_attention_slicing()
        pipe_animate.enable_vae_slicing()

        if cuda_is_available:
            pipe_animate.enable_model_cpu_offload()
        else:
            pipe_animate.to("cpu")

        # Met le modèle en cache
        pipeline_cache['pipe_animate'] = pipe_animate
        print(f"Pipeline AnimateDiff chargé sur {device} avec offload CPU activé.")

        return pipe_animate

    except Exception as e:
        print(f"Erreur lors du chargement du pipeline : {e}")
        # En cas d'échec du chargement du pipeline, on renvoie None pour gérer l'erreur dans la route
        return None


@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_text_to_image_lora():
    """
    Point de terminaison API pour la génération text2image avec un LoRA personnalisé.
    Inclut un système de cache global basé sur le prompt, le style et le contenu du LoRA.
    """

    from src.components.dream_scene_function.utils.cache_index import get_cached_image, save_image_to_cache
    from src.components.dream_scene_function.utils import image_to_base64
    from src.components.dream_scene_function.prompt_engineering_comparaison import choose_best_strategy
    import hashlib
    import uuid

    lora_temp_path = f"temp_lora_{uuid.uuid4()}.safetensors"
    model = LCMTextToImage()
    model.init()

    try:
        # === 1. Lecture des données ===
        data = request.get_json()
        if not data:
            return jsonify(error="Aucune donnée JSON reçue"), 400

        safetensors_b64 = data.get('safetensors')
        prompt = data.get('prompt')
        style_key = data.get('style', "")

        if not safetensors_b64 or not prompt:
            return jsonify(error="Champs manquants: 'safetensors' ou 'prompt' requis"), 400

        # === 2. Décodage du LoRA et hashage pour le cache ===
        safetensors_data = base64.b64decode(safetensors_b64)
        with open(lora_temp_path, "wb") as f:
            f.write(safetensors_data)
        print(f"Fichier LoRA sauvegardé temporairement: {lora_temp_path}")

        lora_hash = hashlib.sha256(safetensors_data).hexdigest()

        # === 3. Construction du prompt final ===
        style_description = consts.STYLES.get(style_key, style_key)
        final_prompt = f"{prompt}, {style_description}"

        # === 4. Préparation des paramètres du cache ===
        params = {
            "prompt": prompt,
            "style_key": style_key,
            "mode": "lora",
            "num_inference_steps": 4,
            "guidance_scale": 1.0,
            "lora_hash": lora_hash,
        }

        # === 5. Vérifie le cache ===
        cached = get_cached_image(**params)
        if cached:
            print(" Image trouvée dans le cache global (LoRA).")
            return jsonify(generated_image=cached)

        print(" Génération d'une nouvelle image (non trouvée dans le cache)...")

        # === 6. Choix automatique de stratégie ===
        final_prompt = choose_best_strategy(final_prompt, mode="lora", lora_path=lora_temp_path)
        print(f"Prompt final choisi : {final_prompt}")

        # === 7. Configuration du LoRA ===
        lora_config = LCMLora(
            base_model_id="Lykon/dreamshaper-8",
            lcm_lora_id=lora_temp_path
        )

        settings = LCMDiffusionSetting()
        settings.prompt = final_prompt
        settings.negative_prompt = "bad quality, worst quality, blurry"
        settings.inference_steps = 4
        settings.use_lcm_lora = True
        settings.lora.enabled = True
        settings.lora.weight = 1.0
        settings.diffusion_task = DiffusionTask.text_to_image.value

        # === 8. Génération de l’image ===
        print(" Génération de l'image LoRA...")
        model.init(lcm_diffusion_setting=settings)
        images = model.generate(lcm_diffusion_setting=settings)
        generated_image = images[0]
        print(" Image générée avec succès !")

        # === 9. Conversion base64 ===
        generated_image_b64 = image_to_base64(generated_image)

        # === 10. Sauvegarde dans le cache global ===
        save_image_to_cache(generated_image_b64, **params)
        print(" Image sauvegardée dans le cache global (LoRA).")

        # === 11. Retour JSON ===
        return jsonify(generated_image=generated_image_b64)

    except Exception as e:
        print(f" Erreur majeure dans /generate/text_to_image_lora: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify(error=str(e)), 500

    finally:
        # Nettoyage du fichier temporaire
        if os.path.exists(lora_temp_path):
            try:
                os.remove(lora_temp_path)
                print(f" Fichier LoRA temporaire supprimé: {lora_temp_path}")
            except Exception as e:
                print(f" Erreur lors de la suppression du fichier temp: {e}")


@app.route('/generate/text_to_animation', methods=['POST'])
def text_to_animation():
    data = request.json
    print(data)
    prompt = data.get('prompt', '')
    style = data.get('style', '')

    pipe_animate = load_pipeline()
    if style != '':
        prompt = f"{prompt}, {consts.STYLES.get(style, '')}"

    output = pipe_animate(
        prompt= prompt,
        negative_prompt="bad quality, worse quality, low resolution",
        num_frames=16,
        guidance_scale=2.0,
        num_inference_steps=6,
        generator=torch.Generator(device).manual_seed(0), # device = cuda ou cpu
    )
    frames = output.frames[0]

    # sanitation simple du prompt pour le nom de fichier
    safe_prompt = ''.join(c if c.isalnum() else '_' for c in prompt)[:50]
    file_name = f"animatelcm_{safe_prompt}.gif"
    out_path = os.path.join(OUTPUT_DIR, file_name)
    export_to_gif(frames, out_path)
    ajouter_filigrane_gif(out_path)
    metadonnees = (f"Prompt : {prompt}, "
                   f"Negative prompt: bad quality, worse quality, low resolution, "
                   f"Steps: 6, Frames: 16, Sampler: LCMScheduler, CFG scale: 2.0, "
                   f"Seed: 0, Size: 512x512, Model: emilianJR/epiCRealism with wangfuyun/AnimateLCM")
    ajouter_metadonnee(out_path, metadonnees)
    generated_video_url = f"http://127.0.0.1:5005/{out_path}"

    # 7. Retour de l'animation encodée en JSON
    return jsonify({
        "generated_video": generated_video_url
    })

@app.route('/static/outputs/<path:filename>')
def serve_generated_video(filename):
    """Permet d’accéder à la vidéo depuis le navigateur"""
    """Permet d’accéder à la vidéo ou au GIF depuis le navigateur"""
    file_path = os.path.join(OUTPUT_DIR, filename)
    if filename.endswith('.gif'):
        return send_file(file_path, mimetype='image/gif')
    return send_file(file_path, mimetype='video/mp4')


@app.route('/generate/get_progress', methods=['POST'])
def get_progress():
    global current_progress

    current_progress += 5
    if current_progress > 95:
        current_progress = 95

    print(f"Envoi de la progression : {current_progress}")

    # Le JavaScript attend "progress_value"
    return jsonify({
        "progress_value": current_progress
    })




if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)
