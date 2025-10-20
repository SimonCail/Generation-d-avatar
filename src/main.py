import os
import io
import base64
import uuid  # Pour les noms de fichiers uniques
import imageio.v3 as iio  # Pour la gestion des images
from flask import Flask, jsonify, request
from flask_cors import CORS

# Imports pour le modèle de génération d'image
import src.user_consts as consts
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from components.dream_scene_function.dream_scene_txt_two_image import dream_scene_txt_two_image
# --- 1. Initialisation de l'application Flask ---
app = Flask(__name__)
CORS(app)


@app.route('/test', methods=['GET'])
def test():
    return jsonify(message='Test réussi.')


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
# --- 5. Lancement de l'application ---
if __name__ == '__main__':
    # host='0.0.0.0' rend le serveur accessible sur votre réseau local
    app.run(debug=True, host='0.0.0.0', port=5005)