import base64
import io
import os
import uuid
import src.user_consts as consts

from flask import Flask, request, jsonify
from flask_cors import CORS

from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask


print("Initialisation du modèle IA (LCMTextToImage)...")
model = LCMTextToImage()

model.init(lcm_diffusion_setting=LCMDiffusionSetting())
print("Modèle IA prêt.")

from flask import Flask, jsonify, request
import base64
import io
import PIL.Image
import threading
import time
from flask_cors import CORS  # Nécessaire pour les appels AJAX
import sys

from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.pipelines.lcm import get_image_to_image_pipeline, get_lcm_model_pipeline
from src.components.dream_scene_function import dream_scene_img_two_image

app = Flask(__name__)
CORS(app)  # Active CORS pour toutes les routes

# --- Chargement des settings ---
lcm_settings = LCMDiffusionSetting()
CORS(app)

# --- Chargement du Txt2Img Model ---
print("Initialisation du modèle Txt2Img...")
model_txt2img = LCMTextToImage()
model_txt2img.init()
print("Modèle Txt2Img prêt.")

print("Initialisation du modèle Img2Img...")
pipeline_img2img = get_image_to_image_pipeline(get_lcm_model_pipeline())
print("Modèle Img2Img prêt.")
print("--- Serveur prêt ---")

@app.route('/api/connecter', methods=['GET'])
def connecter():
    return jsonify(message='La connexion est bien établie.')


@app.route('/test', methods=['GET'])
def test():
    return jsonify(message='Test réussi.')


# --- Route de DÉMARRAGE (ASYNCHRONE) ---
# --- NOUVELLE Route Img2Img ---
@app.route('/generate/image_to_image', methods=['POST'])
def handle_image_to_image():
    data = request.json
    prompt_recu = data.get('prompt')
    style_recu = data.get('style')
    image_b64_recu = data.get('image_base64')

    if not all([prompt_recu, style_recu, image_b64_recu]):
        return jsonify({"error": "Données manquantes (prompt, style ou image)"}), 400

    image_en_base64 = dream_scene_img_two_image(
        img_to_img_pipeline=pipeline_img2img,
        prompt=prompt_recu,
        style_key=style_recu,
        image_base64=image_b64_recu
    )

    if image_en_base64 is None:
        return jsonify({"error": "Erreur interne"}), 500

    return jsonify({"generated_image": image_en_base64})


# --- Route de PROGRESSION ---
current_progress = 0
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



@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_text_to_image_lora():
    """
    Point de terminaison API pour la génération text2image avec un LoRA personnalisé.
    """

    lora_temp_path = f"temp_lora_{uuid.uuid4()}.safetensors"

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


        settings = LCMDiffusionSetting()
        settings.prompt = final_prompt
        settings.negative_prompt = "bad quality, worst quality, blurry"
        settings.inference_steps = 4
        settings.use_lcm_lora = True
        settings.lora.enabled = True
        settings.lora.weight = 1.0
        settings.lora.path = os.path.join(consts.IN_FOLDER, 'LoRA', 'style','3DRedmond15V-LiberteRedmond-3DRenderStyle-3DRenderAF.safetensors')
        settings.diffusion_task = DiffusionTask.text_to_image.value

        print("Configuration du pipeline LoRA...")
        model.init(lcm_diffusion_setting=settings)


        print("Génération de l'image LoRA...")
        images = model.generate(lcm_diffusion_setting=settings)
        generated_image = images[0]
        print("Image générée !")


        buffer = io.BytesIO()
        generated_image.save(buffer, format="PNG")
        generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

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


@app.route('/generate/get_progress', methods=['OPTIONS', 'POST', 'GET'])
def get_progress():
    """
    Route "placeholder" pour la barre de progression.
    Elle ne fait rien, mais évite les erreurs 404.
    """

    if request.method == 'OPTIONS':
        return jsonify(success=True), 200

    return jsonify(progress_value=50, status="running")



if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, threaded=True)
