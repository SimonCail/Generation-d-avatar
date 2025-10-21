import os
import io
import base64
import uuid  # Pour les noms de fichiers uniques
import imageio.v3 as iio  # Pour la gestion des images
from flask import Flask, jsonify, request
from flask_cors import CORS
from PIL import Image, ImageDraw
from flask import Flask, jsonify , request
from flask_cors import CORS
import io
import base64
import os
from datetime import datetime
import base64
import io
import os
import uuid
import src.user_consts as consts

from flask import Flask, request, jsonify
from flask_cors import CORS

from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask
from src.components.dream_scene_function.dream_scene_with_mask import generate_inpainted_image

# Imports pour le modèle de génération d'image
import src.user_consts as consts
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from components.dream_scene_function.dream_scene_txt_two_image import dream_scene_txt_two_image
# --- 1. Initialisation de l'application Flask ---
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
from src.components.dream_scene_function import dream_scene_inter_pos_neg
from src.components.dream_scene_function import dream_scene_inter_one_prompt
from src.components.dream_scene_function import dream_scene_interpolation_two_prompt
from src.user_consts import STYLES

# ==================================================================================
# --- Initialisation Globale du Modèle IA ---
# ==================================================================================
# Nous initialisons le modèle une seule fois au démarrage du serveur
# pour des performances optimales.
# L'instance 'model' sera réutilisée pour chaque requête.
# =ll
print("Initialisation du modèle IA (LCMTextToImage)...")
model = LCMTextToImage()


# Initialise le modèle avec les paramètres par défaut (non-LoRA)
# La fonction init() est "intelligente" et ne reconstruira le pipeline
# que si les paramètres (comme un LoRA) changent.
model.init(lcm_diffusion_setting=LCMDiffusionSetting())
print("Modèle IA prêt.")
# ==================================================================================



app = Flask(__name__)
CORS(app)  # Activez CORS pour votre application Flask



@app.route('/test', methods=['GET'])
def test():
    return jsonify(message='Test réussi.')

OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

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


@app.route('/static/outputs/<path:filename>')
def serve_generated_video(filename):
    """Permet d’accéder à la vidéo depuis le navigateur"""
    return send_file(os.path.join(OUTPUT_DIR, filename), mimetype='video/mp4')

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


current_progress = 0


@app.route('/generate/get_progress', methods=['POST'])
def get_progress():
    global current_progress

    # Simule une progression (par exemple, augmentez-la un peu)
    # Dans une vraie application, un autre thread mettrait à jour cette variable.
    current_progress += 5
    if current_progress > 95:
        current_progress = 95

    print(f"Envoi de la progression : {current_progress}")

    # Le JavaScript attend "progress_value"
    return jsonify({
        "progress_value": current_progress
    })

@app.route("/generate/get_progress", methods=["POST"])
def get_progress():
    return jsonify({"progress": 100})

@app.route("/generate/inpainting", methods=["POST"])
def inpainting():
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
    mask = Image.new("L", image_size, color="black")  # noir = ne rien changer
    draw = ImageDraw.Draw(mask)
    # juste pour le test : petit rectangle au centre
    w, h = image_size
    draw.rectangle((w//4, h//4, 3*w//4, 3*h//4), fill="white")
    return mask


# ==================================================================================
# DEBUT DE LA TÂCHE POUR L'ÉTUDIANT 3
# ==================================================================================
@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_text_to_image_lora():
    """
    Point de terminaison API pour la génération text2image avec un LoRA personnalisé.
    """
    # Génère un nom de fichier unique pour éviter les conflits
    lora_temp_path = f"temp_lora_{uuid.uuid4()}.safetensors"

    try:
        # 1. Récupérer les données JSON envoyées par le client (test_tabs.html)
        data = request.get_json()
        if not data:
            return jsonify(error="Aucune donnée JSON reçue"), 400

        safetensors_b64 = data.get('safetensors')
        prompt = data.get('prompt')
        style_key = data.get('style')  # Récupère la clé de style (ex: "anime")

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

        # 5. --- (VOTRE LOGIQUE DE GÉNÉRATION IA COMMENCE ICI) ---

        # 5a. Configurer le moteur IA pour utiliser ce fichier LoRA
        # Nous utilisons les classes de lcmdiffusion_setting.py

        lora_config = LCMLora(
            # Modèle de base sur lequel appliquer le LoRA.
            # "Lykon/dreamshaper-8" est une valeur par défaut populaire.
            base_model_id="Lykon/dreamshaper-8",

            # C'est la clé ! On passe le CHEMIN de notre fichier temporaire.
            lcm_lora_id=lora_temp_path
        )

        settings = LCMDiffusionSetting(
            prompt=final_prompt,
            negative_prompt="bad quality, worst quality, blurry",  # Ajout d'un prompt négatif
            use_lcm_lora=True,  # Indispensable pour activer le LoRA
            lcm_lora=lora_config,
            inference_steps=1,  # Les LoRA LCM sont très rapides (4-8 étapes)
            image_width=512,
            image_height=512,
            guidance_scale=0.5,  # Les LoRA LCM fonctionnent mieux avec une guidance faible
            diffusion_task=DiffusionTask.text_to_image.value,
        )

        # 5b. Initialiser le pipeline avec la nouvelle configuration
        # model.init() est intelligent et ne rechargera que ce qui a changé
        # (ici, il détectera le nouveau lora_id et reconstruira le pipeline)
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
        traceback.print_exc()  # Imprime la pile d'erreur complète pour le débogage
        return jsonify(error=str(e)), 500

    finally:
        # 7. Nettoyer le fichier LoRA temporaire (TRÈS IMPORTANT)
        # Ce bloc s'exécute TOUJOURS, même si une erreur se produit.
        if os.path.exists(lora_temp_path):
            try:
                os.remove(lora_temp_path)
                print(f"Fichier LoRA temporaire supprimé: {lora_temp_path}")
            except Exception as e:
                print(f"Erreur lors de la suppression du fichier temp: {e}")


# ==================================================================================
# FIN DE LA TÂCHE POUR L'ÉTUDIANT 3
# ==================================================================================

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)
