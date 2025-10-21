from PIL import Image, ImageDraw
from flask import Flask, jsonify , request
from flask_cors import CORS
import io
import base64
import os
from datetime import datetime

from src.components.dream_scene_function.dream_scene_with_mask import generate_inpainted_image
from src.components.dream_scene_function.dream_scene_mask_generator import generate_mask_from_prompt

app = Flask(__name__)
CORS(app)

# Exemple d'une route GET.
@app.route('/api/connecter', methods=['GET'])
def connecter():
    # Se connecter ici à la base de données.
    # Implanter toutes les opérations sur la manipulation des données.
    return jsonify(message='La connexion est bien établie.')

@app.route('/test', methods=['GET'])
def test():
    return jsonify(message='Test réussi.')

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
            # CAS 1 : L'utilisateur a dessiné le masque
            print("--- Mode: Masque Dessiné ---")
            mask_bytes = base64.b64decode(mask_data)
            mask_image = Image.open(io.BytesIO(mask_bytes)).convert("L")
            # inversion du masque
            mask_image = Image.eval(mask_image, lambda x: 255 - x)

        mask_prompt = data.get("mask_prompt", None)
        if mask_prompt and not mask_image:
            # CAS 2 : L'utilisateur a fourni un prompt pour générer le masque
            print(f"--- Mode: Masque Automatique via Prompt : '{mask_prompt}' ---")
            # ======================================================================
            # MODIFICATION CLÉ : On appelle la vraie fonction importée.
            # Elle prend maintenant l'image entière en paramètre, pas juste sa taille.
            mask_image = generate_mask_from_prompt(init_image, mask_prompt)
            # ======================================================================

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
    mask = Image.new("L", image_size, color="black")
    draw = ImageDraw.Draw(mask)
    w, h = image_size
    draw.rectangle((w//4, h//4, 3*w//4, 3*h//4), fill="white")
    return mask


if __name__ == '__main__':
    # Lancement de l'application.
    app.run(debug=True, host='0.0.0.0', port=5005)