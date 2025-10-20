from flask import Flask, jsonify, request
import base64
import io
import PIL.Image
import threading
import time
from flask_cors import CORS  # Nécessaire pour les appels AJAX
import sys

# ====================================================================================
# IMPORTS DES PIPELINES - Remplacé par MOCK en raison de problèmes d'installation de TORCH
# ====================================================================================
try:
    # --- Code réel (désactivé temporairement) ---
    # from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline
    # print("Pipelines de génération réels chargés. Pas de simulation.")

    # --- MOCK (Simulation) pour contourner le problème TORCH/lib.fastsdcpu ---
    def get_lcm_model_pipeline():
        return None


    def get_image_to_image_pipeline(pipeline):
        class MockImgToImgPipeline:
            def __call__(self, image, prompt, negative_prompt, num_inference_steps, guidance_scale,
                         num_images_per_prompt):
                # Simule la génération d'une image simple pour valider le flux de données.
                # Crée un carré rouge 200x200
                mock_image = PIL.Image.new('RGB', (200, 200), color='red')

                class MockResult:
                    def __init__(self, image): self.images = [image]

                return MockResult(mock_image)

        return MockImgToImgPipeline()


    print(
        "MOCK actif: Utilisation de la simulation pour la génération d'images (pour contourner l'échec de TORCH/fastsdcpu).")

except ImportError as e:
    # Ceci devrait être atteint si même le MOCK a des problèmes d'import (e.g., PIL.Image)
    print(f"Erreur fatale même avec le MOCK: {e}")
    raise e

# ====================================================================================
# VARIABLES GLOBALES POUR L'ÉTAT DE LA GÉNÉRATION ASYNCHRONE
# ====================================================================================
generation_status = "idle"
generation_progress = 0
generated_image_result = None  # Contient la chaîne Base64 PURE de l'image générée
generation_thread = None


# ====================================================================================
# THREAD DE GÉNÉRATION (maintenant avec simulation de progression)
# ====================================================================================

def run_img2img_generation(init_image, prompt):
    global generation_status, generation_progress, generated_image_result

    generation_status = "running"
    generation_progress = 0
    generated_image_result = None  # Réinitialiser le résultat

    try:
        # Initialisation des pipelines MOCK (voir ci-dessus)
        pipeline = get_lcm_model_pipeline()
        img_to_img_pipeline = get_image_to_image_pipeline(pipeline)

        negative_prompt = "bad anatomy, deformed, ugly, disfigured"
        num_inference_steps = 4
        guidance_scale = 1

        print(f"\n--- Démarrage de la SIMULATION de génération avec Prompt: '{prompt}' ---")

        # --- SIMULATION DU TEMPS ET DE LA PROGRESSION ---
        total_sim_time = 5.0  # Temps total de la simulation en secondes
        steps = 10
        step_time = total_sim_time / steps

        for i in range(1, steps):
            generation_progress = i * 10
            print(f"SIMULATION: Progression {generation_progress}%")
            time.sleep(step_time)

        # Exécution du pipeline MOCK (retourne une image rouge)
        result = img_to_img_pipeline(
            image=init_image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            num_images_per_prompt=1,
        ).images[0]

        # Encodage de l'image MOCK en Base64 PURE
        buffered = io.BytesIO()
        result.save(buffered, format="PNG")
        generated_image_result = base64.b64encode(buffered.getvalue()).decode('utf-8')

        generation_progress = 100
        generation_status = "done"
        print("--- SIMULATION terminée. Image MOCK (carré rouge) encodée. ---")

    except Exception as e:
        print(f"Erreur dans le thread de SIMULATION: {e}")
        generation_status = "failed"
        generation_progress = 0
        # Stocke l'erreur détaillée pour la route /get_result
        generated_image_result = f'Erreur dans le MOCK de génération : {type(e).__name__} - {str(e)}'


# ====================================================================================
# ROUTES FLASK (inchangées)
# ====================================================================================

app = Flask(__name__)
CORS(app)  # Active CORS pour toutes les routes


# --- Routes simples (inchangées) ---
@app.route('/api/connecter', methods=['GET'])
def connecter():
    return jsonify(message='La connexion est bien établie.')


@app.route('/test', methods=['GET'])
def test():
    return jsonify(message='Test réussi.')


# --- Route de DÉMARRAGE (ASYNCHRONE) ---
@app.route('/generate/image_to_image', methods=['POST'])
def generate_image_to_image_start():
    global generation_thread

    if generation_status == "running":
        return jsonify({'error': 'A generation is already running'}), 409

    try:
        data = request.get_json()
        image_base64 = data.get('image_base64')
        prompt = data.get('prompt')

        if not image_base64 or not prompt:
            return jsonify({'error': 'Missing image_base64 or prompt'}), 400

        # Décodage de l'image d'entrée
        image_data = base64.b64decode(image_base64)
        init_image = PIL.Image.open(io.BytesIO(image_data)).convert("RGB")

        # Démarrer le thread de génération
        generation_thread = threading.Thread(target=run_img2img_generation, args=(init_image, prompt))
        generation_thread.start()

        return jsonify({'status': 'started'})

    except Exception as e:
        return jsonify({'error': f"Échec du démarrage de la génération: {str(e)}"}), 500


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
