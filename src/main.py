import math

import numpy as np
from PIL import Image, ImageDraw
from datetime import datetime
import base64
import io
import os
import uuid
import torch
import imageio.v3 as iio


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
CORS(app, resources={
    r"/generate/*": {"origins": "*"},
    r"/static/outputs/*": {"origins": "*"}
})

pipeline_cache = {}

OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

current_progress = 0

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

        # === Génération de l'image inpaintée ===
        inpainted = generate_inpainted_image(prompt, init_image, mask_image, style)

        # Sauvegarde du résultat
        output_dir = 'static/outputs'
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"inpainted_{timestamp}.png"
        output_path = os.path.join(output_dir, filename)
        inpainted.save(output_path)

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
        print("❌ Erreur inpainting :", e)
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
        # Tente d'utiliser le GPU (cuda)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        cuda_available = torch.cuda.is_available()
        device_map = "auto" if cuda_available else "cpu"
        low_cpu_mem = not cuda_available

        adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM", torch_dtype=dtype, device_map=device_map)
        pipe_animate = AnimateDiffPipeline.from_pretrained(
            "emilianJR/epiCRealism",
            motion_adapter=adapter,
            torch_dtype=dtype,
            device_map = device_map,
            low_cpu_mem_usage = low_cpu_mem
        )
        pipe_animate.scheduler = LCMScheduler.from_config(pipe_animate.scheduler.config, beta_schedule="linear")

        # Chargement des poids LoRA
        pipe_animate.load_lora_weights("wangfuyun/AnimateLCM",
                                       weight_name="AnimateLCM_sd15_t2v_lora.safetensors",
                                       adapter_name="lcm-lora")
        pipe_animate.set_adapters(["lcm-lora"], [0.8])

        # Optimisations pour la mémoire (utilisent 'accelerate' - résout votre problème initial)
        if cuda_available:
            pipe_animate.enable_vae_slicing()
            pipe_animate.enable_model_cpu_offload()
            pipe_animate.to(device)
            print(f"Pipeline AnimateDiff chargé sur GPU ({device}).")
        else:
            # sur CPU, conserver float32 et éviter les mécanismes d'offload qui requièrent CUDA
            pipe_animate.to(device)
            print("Pipeline AnimateDiff chargé en mode CPU (CUDA non disponible).")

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
    """

    lora_temp_path = f"temp_lora_{uuid.uuid4()}.safetensors"
    model = LCMTextToImage()
    model.init()

    try:
        # 1. Récupérer les données JSON envoyées par le client (test_tabs.html)
        data = request.get_json()
        if not data:
            return jsonify(error="Aucune donnée JSON reçue"), 400

        safetensors_b64 = data.get('safetensors')
        prompt = data.get('prompt')
        style_key = data.get('style')

        # 2. Valider les entrées
        if not all([safetensors_b64, prompt]):
            return jsonify(error="Champs manquants: 'safetensors' ou 'prompt' requis"), 400

        # 3. Construire le prompt final avec le style (depuis user_consts.py)
        final_prompt = prompt
        if style_key and style_key in consts.STYLES:
            style_prompt = consts.STYLES[style_key]
            final_prompt = f"{prompt}, {style_prompt}"

        print(f"--- Requête LoRA reçue ---")
        print(f"Prompt final: {final_prompt}")

        # 4. Décoder et sauvegarder le fichier LoRA temporairement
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

        # 5c. Générer l'image
        print("Génération de l'image LoRA...")
        images = model.generate(lcm_diffusion_setting=settings)
        generated_image = images[0]  # Récupère la première image (type PIL.Image)
        print("Image générée !")

        # 5d. Convertir l'image (format PIL) en chaîne base64
        buffer = io.BytesIO()
        generated_image.save(buffer, format="PNG")
        generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        # 6. Renvoyer l'image générée au client
        return jsonify(generated_image=generated_image_b64)

    except Exception as e:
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
        generator=torch.Generator("cpu").manual_seed(0), # cuda ou cpu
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




@app.route('/generate/get_progress', methods=['OPTIONS', 'POST', 'GET'])
def get_progress():
    """
    Route "placeholder" pour la barre de progression.
    Elle ne fait rien, mais évite les erreurs 404.
    """

    if request.method == 'OPTIONS':
        return jsonify(success=True), 200

    return jsonify(progress_value=50, status="running")


@app.route('/generate/post_visualization', methods=['POST'])
def handle_post_visualization():
    """
    Dispatcher mis à jour.
    Gère la génération d'images (3x) OU d'animations (3x)
    en fonction du paramètre 'mode'.
    """
    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    image_b64_recu = data.get('image_base64')
    lora_b64_recu = data.get('lora_base64')
    mode = data.get('mode', 'text')

    if not prompt_recu:
        return jsonify({"error": "Le 'prompt' (Post Content) est manquant"}), 400

    best_prompt = prompt_recu
    style_description = consts.STYLES.get(style_recu, "")
    final_prompt = best_prompt
    if style_description:
        final_prompt = f"{best_prompt}, {style_description}"

    try:

        if mode == 'animation':
            print("Mode Post-Viz détecté : Animation")
            generated_video_urls = []

            pipe_animate = load_pipeline()
            if pipe_animate is None:
                return jsonify(error="Erreur au chargement du pipeline d'animation"), 500

            for i in range(3):
                print(f"Génération Animation {i + 1}/3...")
                generator = torch.Generator("cuda").manual_seed(i)

                output = pipe_animate(
                    prompt=final_prompt,
                    negative_prompt="bad quality, worse quality, low resolution",
                    num_frames=16,
                    guidance_scale=2.0,
                    num_inference_steps=6,
                    generator=generator,
                )
                frames = output.frames[0]

                safe_prompt = ''.join(c if c.isalnum() else '_' for c in final_prompt)[:30]
                file_name = f"anim_{safe_prompt}_{uuid.uuid4()}.gif"
                out_path = os.path.join(OUTPUT_DIR, file_name)
                export_to_gif(frames, out_path)

                generated_video_url = f"http://127.0.0.1:5005/{out_path}"
                generated_video_urls.append(generated_video_url)

            return jsonify({
                "generated_videos": generated_video_urls
            })

        elif lora_b64_recu:
            print("Mode Post-Viz détecté : LoRA")
            generated_images_b64 = []
            lora_temp_path = f"temp_lora_postviz_{uuid.uuid4()}.safetensors"
            try:
                safetensors_data = base64.b64decode(lora_b64_recu)
                with open(lora_temp_path, "wb") as f:
                    f.write(safetensors_data)

                lora_config = LCMLora(
                    base_model_id="Lykon/dreamshaper-8",
                    lcm_lora_id=lora_temp_path
                )
                settings = LCMDiffusionSetting(
                    prompt=final_prompt,
                    negative_prompt="bad quality, worst quality, blurry",
                    use_lcm_lora=True,
                    lcm_lora=lora_config,
                    inference_steps=4,
                    image_width=512,
                    image_height=512,
                    guidance_scale=1.0,
                    diffusion_task=DiffusionTask.text_to_image.value,
                )

                model = LCMTextToImage()
                model.init(lcm_diffusion_setting=settings)

                for i in range(3):
                    print(f"Génération LoRA {i + 1}/3...")
                    images = model.generate(lcm_diffusion_setting=settings)
                    buffer = io.BytesIO()
                    images[0].save(buffer, format="PNG")
                    img_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
                    generated_images_b64.append(img_b64)

            finally:
                if os.path.exists(lora_temp_path):
                    os.remove(lora_temp_path)

            return jsonify({
                "generated_images": generated_images_b64
            })


        elif image_b64_recu:  # Note: 'elif'
            print("Mode Post-Viz détecté : Img2Img")
            generated_images_b64 = []
            for i in range(3):
                print(f"Génération Img2Img {i + 1}/3...")
                img_b64 = dream_scene_img_two_image(
                    prompt=final_prompt,
                    style_key=style_recu,
                    image_base64=image_b64_recu
                )
                if img_b64:
                    generated_images_b64.append(img_b64)

            return jsonify({
                "generated_images": generated_images_b64
            })

        else:
            print("Mode Post-Viz détecté : Txt2Img")
            generated_images_b64 = []
            print("Initialisation du modèle LCM pour Post-Viz...")
            model = LCMTextToImage()
            model.init()
            lcm_diffusion_setting = LCMDiffusionSetting()
            lcm_diffusion_setting.prompt = final_prompt
            print("Modèle initialisé.")

            for i in range(3):
                print(f"Génération Txt2Img {i + 1}/3...")
                result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
                image = result[0]

                buffer = io.BytesIO()
                iio.imwrite(buffer, image, format="PNG")
                image_bytes = buffer.getvalue()
                image_base64 = base64.b64encode(image_bytes).decode('utf-8')
                generated_images_b64.append(image_base64)

            return jsonify({
                "generated_images": generated_images_b64
            })

    except Exception as e:
        print(f"Erreur majeure dans /generate/post_visualization: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify(error=str(e)), 500



if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)
