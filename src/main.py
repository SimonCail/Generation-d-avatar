from PIL import Image, ImageDraw
from datetime import datetime
import base64
import io
import os
import uuid
import torch
import random  # Ajouté pour le placeholder de classement

from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif

from src.components.dream_scene_function.dream_scene_with_mask import generate_inpainted_image

import src.user_consts as consts
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
# MODIFICATION: Importation de la fonction mise à jour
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

# --- DÉBUT BLOC AJOUTÉ : Galerie et Classement ---

# Stockage en mémoire simple pour toutes les images générées (base64, score)
# Dans une vraie application, vous utiliseriez une base de données.
gallery_images = []


def classify_and_sort_images(base64_images_list):
    """
    !!! PLACEHOLDER À REMPLACER !!!

    Ceci est un simulateur. Il classe les images au hasard.
    Vous devez remplacer cette fonction pour appeler votre VRAI modèle IA de classement.

    Entrée: Une liste de 4 strings base64.
    Sortie: Une liste de tuples (image_base64, score_qualite),
            triée de la meilleure (score le plus élevé) à la moins bonne (score le plus bas).
    """
    print("--- ATTENTION : Utilisation du CLASSEMENT SIMULÉ (PLACEHOLDER) ---")

    scored_images = []
    for img_b64 in base64_images_list:
        # Simule un score de qualité en appelant votre modèle IA ici
        # Pour l'instant, nous utilisons un score aléatoire
        score = random.uniform(0.1, 1.0)
        scored_images.append((img_b64, score))

    # Trie la liste par score, en ordre décroissant (meilleur score en premier)
    scored_images.sort(key=lambda x: x[1], reverse=True)

    print(f"Classement (simulé) terminé. Meilleur score: {scored_images[0][1]:.2f}")
    return scored_images


# --- FIN BLOC AJOUTÉ ---


@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def generate_text_to_image_interpolation():
    # ... (votre code existant reste inchangé) ...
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

    # --- DÉBUT DE LA MODIFICATION ---

    # 1. dream_scene_txt_two_image retourne maintenant une LISTE de 4 images base64
    images_en_base64_liste = dream_scene_txt_two_image(prompt_recu, style_recu)

    if not images_en_base64_liste or len(images_en_base64_liste) == 0:
        return jsonify({"error": "Erreur interne lors de la génération des images"}), 500

    # 2. Classer les 4 images (en utilisant le placeholder pour l'instant)
    # Ceci retourne une liste triée : [(meilleure_img_b64, score), ..., (pire_img_b64, score)]
    sorted_scored_images = classify_and_sort_images(images_en_base64_liste)

    # 3. Ajouter TOUTES les images classées à la galerie globale
    # (Elles sont déjà triées, mais la galerie les re-trie au cas où)
    gallery_images.extend(sorted_scored_images)

    # 4. Sélectionner la MEILLEURE image (celle à l'index 0) pour la renvoyer
    best_image_b64 = sorted_scored_images[0][0]

    return jsonify({
        "generated_image": best_image_b64  # Ne renvoie que la meilleure
    })
    # --- FIN DE LA MODIFICATION ---


@app.route("/generate/inpainting", methods=["POST"])
def inpainting():
    # ... (votre code existant reste inchangé) ...
    try:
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
            # inversion du masque
            mask_image = Image.eval(mask_image, lambda x: 255 - x)

        mask_prompt = data.get("mask_prompt", None)
        if mask_prompt and not mask_image:
            mask_image = generate_mask_from_prompt(mask_prompt, init_image.size)

        if mask_image is None:
            return jsonify({"error": "Mask could not be created or found."}), 400

        inpainted = generate_inpainted_image(prompt, init_image, mask_image, style)

        output_dir = 'static/outputs'
        os.makedirs(output_dir, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"inpainted_{timestamp}.png"
        output_path = os.path.join(output_dir, filename)

        inpainted.save(output_path)
        print(f"Image sauvegardée avec succès ici : {output_path}")

        buffered_output = io.BytesIO()
        inpainted.save(buffered_output, format="PNG")
        generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")

        mask_base64 = None
        if mask_image:
            buffered_mask = io.BytesIO()
            mask_image.save(buffered_mask, format="PNG")
            mask_base64 = base64.b64encode(buffered_mask.getvalue()).decode("utf-8")

        # --- AJOUT FUTUR (POUR VOUS) ---
        # Si vous voulez aussi classer l'inpainting, vous devriez :
        # 1. Générer 4 versions de l'inpainting
        # 2. Les classer avec `classify_and_sort_images`
        # 3. Les ajouter à `gallery_images`
        # 4. Renvoyer uniquement la meilleure `generated_base64`
        # Pour l'instant, on n'ajoute pas l'image inpaintée à la galerie.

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
    # ... (votre code existant reste inchangé) ...
    mask = Image.new("L", image_size, color="black")
    draw = ImageDraw.Draw(mask)
    w, h = image_size
    draw.rectangle((w // 4, h // 4, 3 * w // 4, 3 * h // 4), fill="white")
    return mask


@app.route('/generate/image_to_image', methods=['POST'])
def handle_image_to_image():
    # ... (votre code existant reste inchangé) ...
    # --- AJOUT FUTUR (POUR VOUS) ---
    # Comme pour l'inpainting, vous devrez modifier
    # `dream_scene_img_two_image` pour générer 4 images,
    # les classer ici, les ajouter à `gallery_images`,
    # et ne renvoyer que la meilleure.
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
    # ... (votre code existant reste inchangé) ...
    """Charge et configure le pipeline AnimateDiff sur le GPU."""
    if 'pipe_animate' in pipeline_cache:
        return pipeline_cache['pipe_animate']

    try:
        # Tente d'utiliser le GPU (cuda)
        device = "cuda"
        dtype = torch.float16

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
        pipe_animate.enable_vae_slicing()
        pipe_animate.enable_model_cpu_offload()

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
    # ... (votre code existant reste inchangé) ...
    # --- AJOUT FUTUR (POUR VOUS) ---
    # Vous devrez aussi modifier cette fonction pour :
    # 1. Configurer `LCMDiffusionSetting` pour 4 images
    # 2. Recevoir les 4 images de `model.generate`
    # 3. Les classer, les ajouter à `gallery_images`
    # 4. Renvoyer la meilleure.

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
            # num_images_per_prompt = 4 <--- AJOUTEZ CECI LORSQUE PRÊT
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
    # ... (votre code existant reste inchangé) ...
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
        generator=torch.Generator("cuda").manual_seed(0),  # cuda ou cpu
    )
    frames = output.frames[0]

    # sanitation simple du prompt pour le nom de fichier
    safe_prompt = ''.join(c if c.isalnum() else '_' for c in prompt)[:50]
    file_name = f"animatelcm_{safe_prompt}.gif"
    out_path = os.path.join(OUTPUT_DIR, file_name)
    export_to_gif(frames, out_path)

    generated_video_url = f"http://127.0.0.1:5005/{out_path}"

    # 7. Retour de l'animation encodée en JSON
    return jsonify({
        "generated_video": generated_video_url
    })


@app.route('/static/outputs/<path:filename>')
def serve_generated_video(filename):
    # ... (votre code existant reste inchangé) ...
    """Permet d’accéder à la vidéo depuis le navigateur"""
    """Permet d’accéder à la vidéo ou au GIF depuis le navigateur"""
    file_path = os.path.join(OUTPUT_DIR, filename)
    if filename.endswith('.gif'):
        return send_file(file_path, mimetype='image/gif')
    return send_file(file_path, mimetype='video/mp4')


@app.route('/generate/get_progress', methods=['OPTIONS', 'POST', 'GET'])
def get_progress():
    # ... (votre code existant reste inchangé) ...
    """
    Route "placeholder" pour la barre de progression.
    Elle ne fait rien, mais évite les erreurs 404.
    """

    if request.method == 'OPTIONS':
        return jsonify(success=True), 200

    return jsonify(progress_value=50, status="running")


# --- DÉBUT ROUTE AJOUTÉE ---

@app.route('/gallery/all_images', methods=['GET'])
def get_all_images():
    """
    Point de terminaison pour que le frontend récupère toutes les images de la galerie.
    """
    try:
        # Trie la galerie globale par score, en ordre ASCENDANT (de la moins bonne à la meilleure)
        # pour correspondre à la disposition de votre screenshot (en haut à gauche -> en bas à droite)
        sorted_gallery = sorted(gallery_images, key=lambda x: x[1], reverse=False)

        # Ne renvoie que les strings base64, dans l'ordre (de la moins bonne à la meilleure)
        images_to_display = [img_b64 for img_b64, score in sorted_gallery]

        return jsonify({"images": images_to_display})

    except Exception as e:
        print(f"Erreur lors de la récupération de la galerie: {e}")
        return jsonify(error=str(e)), 500


# --- FIN ROUTE AJOUTÉE ---


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)