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
from lib.fastsdcpu.pipelines.lcm import get_image_to_image_pipeline
from src.components.dream_scene_function import dream_scene_img_two_image

app = Flask(__name__)
CORS(app)  # Active CORS pour toutes les routes

# --- Chargement des settings ---
lcm_settings = LCMDiffusionSetting()

# --- Chargement du Txt2Img Model ---
print("Initialisation du modèle Txt2Img...")
model_txt2img = LCMTextToImage()
model_txt2img.init() # Charge la pipeline Txt2Img dans model_txt2img.pipeline
print("Modèle Txt2Img prêt.")

# --- Chargement du Img2Img Model (en réutilisant les composants) ---
print("Initialisation du modèle Img2Img...")
# On passe la pipeline de base au constructeur Img2Img pour réutiliser les poids !
pipeline_img2img = get_image_to_image_pipeline(model_txt2img.pipeline)
print("Modèle Img2Img prêt.")
print("--- Serveur prêt ---")
# --- Routes simples (inchangées) ---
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
    image_b64_recu = data.get('image_base64')  # Récupère l'image d'entrée

    if not all([prompt_recu, style_recu, image_b64_recu]):
        return jsonify({"error": "Données manquantes (prompt, style ou image)"}), 400

    # Appelle la NOUVELLE fonction avec le NOUVEAU pipeline
    image_en_base64 = dream_scene_img_two_image(
        img_to_img_pipeline=pipeline_img2img,  # Passe le pipeline img2img
        prompt=prompt_recu,
        style_key=style_recu,
        image_base64=image_b64_recu  # Passe l'image d'entrée
    )

    if image_en_base64 is None:
        return jsonify({"error": "Erreur interne"}), 500

    # Le JS attend "generated_image"
    return jsonify({"generated_image": image_en_base64})


# --- Route de PROGRESSION ---
@app.route('/generate/get_progress', methods=['POST'])
def get_progress():
    return jsonify({
        'status': generation_status,
        'progress_value': generation_progress
    })


# --- Route de RÉSULTAT ---
@app.route('/generate/get_result', methods=['POST'])
def get_result():
    global generated_image_result, generation_status

    if generation_status == "done":
        # Récupère la chaîne Base64 PURE
        img_base64 = generated_image_result

        # Réinitialisation de l'état pour la prochaine exécution
        generated_image_result = None
        generation_status = "idle"

        # Renvoie la Base64 pure dans la clé 'generated_image'
        return jsonify({
            'status': 'done',
            'generated_image': img_base64
        })

    elif generation_status == "failed":
        # Capture de l'erreur pour le front-end
        error_message = generated_image_result if generated_image_result else 'Generation failed in the backend thread'

        # Réinitialisation de l'état pour la prochaine exécution
        generation_status = "idle"
        generated_image_result = None

        # Renvoie l'erreur détaillée pour que le front-end puisse l'afficher
        return jsonify({'status': 'failed', 'error': error_message}), 500

    else:
        # Si le front-end appelle trop tôt (status running)
        return jsonify({'status': generation_status, 'message': 'Image not ready yet'}), 202


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, threaded=True)
