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


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, threaded=True)
