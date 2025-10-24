import math

import numpy as np
from PIL import Image, ImageDraw
from datetime import datetime
import base64
import io
import os
import torch
from diskcache import Cache
import random
import uuid


from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif

from src.components.add_metadata import ajouter_metadonnee
from src.components.add_watermark import ajouter_filigrane_gif
from src.components.dream_scene_function.dream_scene_with_mask import generate_inpainted_image
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask

import src.user_consts as consts

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from src.components.dream_scene_function import dream_scene_img_two_image, choose_best_strategy, \
    dream_scene_txt_two_image
from src.components.dream_scene_function.utils.scoreboard import make_callback, classify_and_sort_images
from src.components.dream_scene_function import dream_scene_inter_pos_neg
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
gallery_images = []

# Chemin du cache
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "static", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
cache = Cache(CACHE_DIR)

@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def generate_text_to_image_interpolation():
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
    global current_progress
    current_progress = 0
    data = request.get_json(force=True)
    prompt_recu = data.get("prompt")
    style_recu = data.get("style")

    if not prompt_recu:
        return jsonify({"error": "Le champ 'prompt' est manquant dans la requête"}), 400
    print(f"Prompt : {prompt_recu} | Style : {style_recu}")

    base64_images_list = []
    num_images_to_generate = 4

    for i in range(num_images_to_generate):
        seed = random.randint(0, 2 ** 32 - 1)
        print(f" Génération image {i + 1}/{num_images_to_generate} avec seed {seed}...")
        try:

            image_b64 = dream_scene_txt_two_image(prompt_recu, style_recu, seed=seed)

            if not image_b64:
                raise ValueError("Image non générée (None)")

            base64_images_list.append(image_b64)

        except Exception as e:
            print(f" Erreur génération image {i + 1}: {e}")
            return jsonify({"error": f"Erreur génération image {i + 1}: {str(e)}"}), 500

        current_progress = 10 + int(((i + 1) / num_images_to_generate) * 80)
        print(f"Progression: {current_progress}%")
    print(" Génération Txt2Img terminée. Classement des images...")
    current_progress = 95
    try:
        sorted_scored_images = classify_and_sort_images(base64_images_list)
        gallery_images.extend(sorted_scored_images)
        best_image_b64 = sorted_scored_images[0][0]

    except Exception as e:
        print(f" Erreur lors du classement des images : {e}")
        best_image_b64 = base64_images_list[0]
        gallery_images.extend([(img_b64, 0.0) for img_b64 in base64_images_list])

    current_progress = 100
    print(" Processus terminé avec succès.")
    return jsonify({
        "generated_image": best_image_b64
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
    global current_progress
    current_progress = 0

    try:
        data = request.get_json()
        prompt = data.get("prompt", "")
        style = data.get("style", "")
        image_base64 = data.get("image_base64", None)

        if not image_base64:
            return jsonify({"error": "No base64 image provided"}), 400

        # --- On charge l'image initiale ---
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

        base64_images_list = []
        num_images_to_generate = 1
        current_progress = 10

        for i in range(num_images_to_generate):
            g_scale = 1.0 + (i * 0.01)
            print(f"Génération inpainting {i + 1}/{num_images_to_generate} (Guidance: {g_scale})...")

            inpainted_pil_image = generate_inpainted_image(
                prompt=prompt,
                style_key=style,
                image_base=init_image,
                mask_base=mask_image,
                guidance_scale=g_scale
            )

            # Sauvegarde du résultat
            output_dir = 'static/outputs'
            os.makedirs(output_dir, exist_ok=True)

            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"inpainted_{timestamp}.png"
            output_path = os.path.join(output_dir, filename)

            inpainted_pil_image.save(output_path)
            print(f"Image sauvegardée avec succès ici : {output_path}")

            # Conversion de l'image PIL en base64
            buffered_output = io.BytesIO()
            inpainted_pil_image.save(buffered_output, format="PNG")
            generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
            base64_images_list.append(generated_base64)

            # On met à jour la progression
            current_progress = 10 + int(((i + 1) / num_images_to_generate) * 80)
            print(f"Progrès: {current_progress}%")

        print("Génération Inpainting terminée. Classement...")
        current_progress = 95
        sorted_scored_images = classify_and_sort_images(base64_images_list)
        current_progress = 98
        gallery_images.extend(sorted_scored_images)
        best_image_b64 = sorted_scored_images[0][0]

        # On convertie le masque en base64 pour l'affichage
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
        current_progress = 0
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
    global current_progress
    current_progress = 0

    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    image_b64_recu = data.get('image_base64')

    if not all([prompt_recu, image_b64_recu]):
        return jsonify({"error": "Données manquantes (prompt ou image)"}), 400

    base64_images_list = []
    num_images_to_generate = 4
    current_progress = 10

    for i in range(num_images_to_generate):
        g_scale = 0.0 + (i * 0.01)
        print(f"Génération img2img {i + 1}/{num_images_to_generate} (Guidance: {g_scale})...")

        try:
            image_b64 = dream_scene_img_two_image(
                prompt=prompt_recu,
                style_key=style_recu,
                image_base64=image_b64_recu,
                guidance_scale=g_scale
            )

            if not image_b64:
                raise ValueError("Image non générée (None)")

            base64_images_list.append(image_b64)

            current_progress = 10 + int(((i + 1) / num_images_to_generate) * 80)
            print(f"Progrès: {current_progress}%")

        except Exception as e:
            print(f" Erreur génération image {i + 1}: {e}")
            return jsonify({"error": f"Erreur génération image {i + 1}: {str(e)}"}), 500

    print("Génération Img2Img terminée. Classement...")
    current_progress = 95
    sorted_scored_images = classify_and_sort_images(base64_images_list)
    gallery_images.extend(sorted_scored_images)
    best_image_b64 = sorted_scored_images[0][0]
    current_progress = 100

    return jsonify({
        "generated_image": best_image_b64
    })

@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_text_to_image_lora():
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
        force_regen = data.get('force_regen', False)

        if not all([safetensors_b64, prompt]):
            return jsonify(error="Champs manquants: 'safetensors' ou 'prompt' requis"), 400

        # --- Construction du prompt final ---
        final_prompt = prompt
        if style_key and style_key in consts.STYLES:
            style_prompt = consts.STYLES[style_key]
            final_prompt = f"{prompt}, {style_prompt}"

        print(f"Prompt final: {final_prompt}")

        final_prompt = choose_best_strategy(final_prompt, mode="lora")

        # --- Sauvegarde temporaire du fichier LoRA ---
        try:
            safetensors_data = base64.b64decode(safetensors_b64)
            with open(lora_temp_path, "wb") as f:
                f.write(safetensors_data)
            print(f"Fichier LoRA sauvegardé temporairement: {lora_temp_path}")
        except Exception as e:
            print(f"Erreur décodage/sauvegarde LoRA: {str(e)}")
            return jsonify(error=f"Erreur lors du décodage/sauvegarde du fichier LoRA: {str(e)}"), 400

        # --- Configuration de la pipeline LoRA ---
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

        # --- Génération de clé de cache (sans seed pour rester stable) ---
        from src.components.dream_scene_function.utils.cache_index import make_key, cache, save_image_to_cache, get_cached_image

        key_params = {
            "prompt": final_prompt,
            "lora_path": os.path.basename(lora_temp_path),
            "inference_steps": settings.inference_steps,
            "guidance_scale": settings.guidance_scale,
            "width": settings.image_width,
            "height": settings.image_height,
            "use_lora": True
        }

        cached_image = None if force_regen else get_cached_image(**key_params)
        if cached_image:
            print(f"[DISKCACHE] Image trouvée dans le cache (clé: {make_key(**key_params)})")
            current_progress = 100
            return jsonify(generated_image=cached_image)

        # --- Initialisation du pipeline ---
        print("Configuration du pipeline LoRA...")
        model.init(lcm_diffusion_setting=settings)

        # --- Génération des images avec SEED ALÉATOIRE ---
        base64_images_list = []
        num_images_to_generate = 1
        current_progress = 10

        print(f"Génération de {num_images_to_generate} images LoRA (avec seeds aléatoires)...")

        for i in range(num_images_to_generate):
            seed = random.randint(0, 2**32 - 1)
            torch.manual_seed(seed)
            print(f"Génération image LoRA {i + 1}/{num_images_to_generate} avec seed {seed}...")

            images = model.generate(lcm_diffusion_setting=settings)
            generated_image = images[0]

            buffer = io.BytesIO()
            generated_image.save(buffer, format="PNG")
            generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
            base64_images_list.append(generated_image_b64)

            current_progress = 10 + int(((i + 1) / num_images_to_generate) * 80)
            print(f"Progrès: {current_progress}%")

        # --- Classement esthétique ---
        print("Classement des images...")
        current_progress = 95
        sorted_scored_images = classify_and_sort_images(base64_images_list)
        best_image_b64 = sorted_scored_images[0][0]
        gallery_images.extend(sorted_scored_images)

        # --- Sauvegarde de la meilleure image dans le cache ---
        save_image_to_cache(best_image_b64, **key_params)
        print(f"[DISKCACHE] Image sauvegardée dans le cache global (clé: {make_key(**key_params)})")

        current_progress = 100
        print(" LoRA terminé avec succès.")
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



def load_pipeline():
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
        return None


# --- Route Animation ---
@app.route('/generate/text_to_animation', methods=['POST'])
def text_to_animation():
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

    num_steps = 6
    current_progress = 5
    callback_fn = make_callback(total_steps=num_steps, progress_start=5, progress_end=95)

    output = pipe_animate(
        prompt= prompt,
        negative_prompt="bad quality, worse quality, low resolution",
        num_frames=16,
        guidance_scale=2.0,
        num_inference_steps=6,
        generator=torch.Generator(device).manual_seed(0), # device = cuda ou cpu
        callback=callback_fn,
        callback_steps=1
    )
    frames = output.frames[0]
    current_progress = 98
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
    current_progress = 100

    return jsonify({
        "generated_video": generated_video_url
    })


@app.route('/static/outputs/<path:filename>')
def serve_generated_video(filename):
    file_path = os.path.join(OUTPUT_DIR, filename)
    if filename.endswith('.gif'):
        return send_file(file_path, mimetype='image/gif')
    return send_file(file_path, mimetype='video/mp4')


@app.route('/generate/get_progress', methods=['OPTIONS', 'POST', 'GET'])
def get_progress():
    global current_progress
    if request.method == 'OPTIONS':
        return jsonify(success=True), 200
    status = "running"
    progress_to_return = current_progress
    if progress_to_return >= 100:
        status = "complete"
        progress_to_return = 100
    elif progress_to_return <= 0:
        status = "idle"
        progress_to_return = 0
    return jsonify(progress_value=progress_to_return, status=status)


@app.route('/gallery/all_images', methods=['GET'])
def get_all_images():
    try:
        sorted_gallery = sorted(gallery_images, key=lambda x: x[1], reverse=False)
        images_to_display = [img_b64 for img_b64, score in sorted_gallery]
        return jsonify({"images": images_to_display})
    except Exception as e:
        print(f"Erreur lors de la récupération de la galerie: {e}")
        return jsonify(error=str(e)), 500

@app.route('/generate/post_visualization', methods=['POST'])
def handle_post_visualization():
    """
    Dispatcher complet pour la Post Visualization :
    - text → dream_scene_txt_two_image
    - image → dream_scene_img_two_image
    - lora → generate_text_to_image_lora
    - animation → AnimateDiffPipeline
    Avec support du cache DiskCache + classement esthétique + 3 images renvoyées.
    """
    global current_progress, gallery_images
    current_progress = 0

    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    image_b64_recu = data.get('image_base64')
    lora_b64_recu = data.get('lora_base64')
    mode = data.get('mode', 'text')
    force_regen = data.get('force_regen', False)

    if not prompt_recu:
        return jsonify({"error": "Le 'prompt' est manquant"}), 400

    style_description = consts.STYLES.get(style_recu, "")
    final_prompt = f"{prompt_recu}, {style_description}" if style_description else prompt_recu

    print(f"=== POST-VIZ MODE: {mode.upper()} ===")
    print(f"Prompt final : {final_prompt}")
    current_progress = 5

    try:
        # === Animation ===
        if mode == 'animation':
            print("Mode : Animation")
            generated_video_urls = []
            pipe_animate = load_pipeline()
            if pipe_animate is None:
                return jsonify(error="Erreur au chargement du pipeline d'animation"), 500

            for i in range(3):
                seed = random.randint(0, 2**32 - 1)
                print(f"Génération animation {i + 1}/3 (seed {seed})...")
                generator = torch.Generator(device).manual_seed(seed)
                output = pipe_animate(
                    prompt=final_prompt,
                    negative_prompt="bad quality, worse quality, low resolution",
                    num_frames=16,
                    guidance_scale=2.0,
                    num_inference_steps=6,
                    generator=generator
                )
                frames = output.frames[0]
                safe_prompt = ''.join(c if c.isalnum() else '_' for c in final_prompt)[:40]
                file_name = f"anim_postviz_{safe_prompt}_{uuid.uuid4()}.gif"
                out_path = os.path.join(OUTPUT_DIR, file_name)
                export_to_gif(frames, out_path)
                generated_video_urls.append(f"http://127.0.0.1:5005/{out_path}")
                current_progress = 10 + int(((i + 1) / 3) * 80)

            current_progress = 100
            return jsonify({
                "generated_videos": generated_video_urls,
                "best_video": generated_video_urls[0]
            })

        # === LoRA ===
        elif lora_b64_recu:
            print("Mode : LoRA (classement + cache + galerie)")
            from src.components.dream_scene_function.utils.cache_index import (
                make_key, save_image_to_cache, get_cached_image
            )

            key_params = {"prompt": final_prompt, "lora_hash": str(hash(lora_b64_recu)), "use_lora": True}
            cached_images = None if force_regen else get_cached_image(**key_params)
            if cached_images:
                print(f"[DISKCACHE] Images trouvées ({make_key(**key_params)})")
                return jsonify({"generated_images": cached_images, "best_image": cached_images[0]})

            from src.main import generate_text_to_image_lora
            generated_images = []

            for i in range(3):
                print(f"Génération LoRA {i + 1}/3...")
                request_data = {"safetensors": lora_b64_recu, "prompt": prompt_recu, "style": style_recu, "force_regen": True}
                with app.test_request_context(json=request_data):
                    response = generate_text_to_image_lora()
                    json_resp = response.get_json()
                    if "generated_image" in json_resp:
                        generated_images.append(json_resp["generated_image"])
                current_progress = 10 + int(((i + 1) / 3) * 80)

            if not generated_images:
                return jsonify(error="Erreur lors de la génération LoRA."), 500

            current_progress = 95
            sorted_images = classify_and_sort_images(generated_images)
            best_image = sorted_images[0][0]
            all_images_sorted = [img for img, _ in sorted_images]

            gallery_images.extend(sorted_images)

            save_image_to_cache(all_images_sorted, **key_params)
            current_progress = 100

            return jsonify({"generated_images": all_images_sorted, "best_image": best_image})

        # === Img2Img ===
        elif image_b64_recu:
            print("Mode : Img2Img (classement + cache + galerie)")
            from src.components.dream_scene_function.utils.cache_index import (
                make_key, save_image_to_cache, get_cached_image
            )

            key_params = {"prompt": final_prompt, "style": style_recu, "use_img2img": True}
            cached_images = None if force_regen else get_cached_image(**key_params)
            if cached_images:
                print(f"[DISKCACHE] Images trouvées ({make_key(**key_params)})")
                return jsonify({"generated_images": cached_images, "best_image": cached_images[0]})

            generated_images = []
            for i in range(3):
                print(f"Génération Img2Img {i + 1}/3...")
                img_b64 = dream_scene_img_two_image(
                    prompt=final_prompt,
                    style_key=style_recu,
                    image_base64=image_b64_recu,
                    guidance_scale=1.0 + (i * 0.1)
                )
                if img_b64:
                    generated_images.append(img_b64)
                current_progress = 10 + int(((i + 1) / 3) * 80)

            current_progress = 95
            sorted_images = classify_and_sort_images(generated_images)
            best_image = sorted_images[0][0]
            all_images_sorted = [img for img, _ in sorted_images]

            gallery_images.extend(sorted_images)

            save_image_to_cache(all_images_sorted, **key_params)
            current_progress = 100

            return jsonify({"generated_images": all_images_sorted, "best_image": best_image})

        # === Txt2Img ===
        else:
            print("Mode : Txt2Img (classement + cache + galerie)")
            from src.components.dream_scene_function.utils.cache_index import (
                make_key, save_image_to_cache, get_cached_image
            )

            key_params = {"prompt": final_prompt, "style": style_recu, "use_txt2img": True}
            cached_images = None if force_regen else get_cached_image(**key_params)
            if cached_images:
                print(f"[DISKCACHE] Images trouvées ({make_key(**key_params)})")
                return jsonify({"generated_images": cached_images, "best_image": cached_images[0]})

            generated_images = []
            for i in range(3):
                seed = random.randint(0, 2**32 - 1)
                print(f"Génération Txt2Img {i + 1}/3 (seed {seed})...")
                img_b64 = dream_scene_txt_two_image(final_prompt, style_recu, seed=seed)
                if img_b64:
                    generated_images.append(img_b64)
                current_progress = 10 + int(((i + 1) / 3) * 80)

            current_progress = 95
            sorted_images = classify_and_sort_images(generated_images)
            best_image = sorted_images[0][0]
            all_images_sorted = [img for img, _ in sorted_images]

            gallery_images.extend(sorted_images)

            save_image_to_cache(all_images_sorted, **key_params)
            current_progress = 100

            return jsonify({"generated_images": all_images_sorted, "best_image": best_image})

    except Exception as e:
        current_progress = 0
        print(f"Erreur majeure dans /generate/post_visualization : {e}")
        import traceback
        traceback.print_exc()
        return jsonify(error=str(e)), 500





if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)
