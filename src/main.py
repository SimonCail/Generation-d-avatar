import math
from PIL import Image, ImageDraw
import base64
import io
import os
from diskcache import Cache
import random
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

pipeline_cache = {}

current_progress = 0
gallery_images = []

# Chemin du cache
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(BASE_DIR, "static", "cache")
os.makedirs(CACHE_DIR, exist_ok=True)
cache = Cache(CACHE_DIR)

OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def find_random_file(extensions):

    files = []
    try:
        # Parcourir les fichiers dans le répertoire
        for filename in os.listdir(OUTPUT_DIR):
            for extension in extensions:
                if filename.lower().endswith(extension):
                    # Construire le chemin complet
                    full_path = os.path.join(OUTPUT_DIR, filename)
                    files.append(full_path)

        # Vérifier si des fichiers .mp4 ont été trouvés
        if files:
            # Retourner un élément aléatoire de la liste
            return random.choice(files)
        else:
            # Aucun fichier .mp4 trouvé
            return None

    except FileNotFoundError:
        print(f"Erreur: Le chemin spécifié n'existe pas: {OUTPUT_DIR}")
        return None
    except Exception as e:
        print(f"Une erreur inattendue s'est produite: {e}")
        return None

@app.route('/generate/text_to_image_interpolation', methods=['POST'])
def generate_text_to_image_interpolation():

    global current_progress
    video_extension = ['.mp4']
    video_path = find_random_file(video_extension)
    generated_video_url = f"http://127.0.0.1:5005/{video_path}"
    current_progress = 100
    return jsonify({
        "message": "Génération terminée.",
        "generated_video": generated_video_url
    })


@app.route('/generate/text_to_image', methods=['POST'])
def handle_text_to_image():

    global current_progress
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_path = find_random_file(image_extensions)
    image = Image.open(image_path).convert("RGB")
    # Conversion de l'image PIL en base64
    buffered_output = io.BytesIO()
    image.save(buffered_output, format="PNG")
    generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
    current_progress = 100
    print(" Processus terminé avec succès.")
    return jsonify({
        "generated_image": generated_base64
    })

@app.route('/generate/avatar', methods=['POST'])
def handle_avatar_generation():
    try:
        global current_progress
        image_extensions = ['.png', '.jpg', '.jpeg']
        image_path = find_random_file(image_extensions)
        image = Image.open(image_path).convert("RGB")
        # Conversion de l'image PIL en base64
        buffered_output = io.BytesIO()
        image.save(buffered_output, format="PNG")
        generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
        current_progress = 100
        return jsonify({
            "generated_avatars": generated_base64
        })

    except Exception as e:
        print(f"ERREUR MAJEURE dans /generate/avatar : {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route("/generate/inpainting", methods=["POST"])
def inpainting():

    global current_progress
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_path = find_random_file(image_extensions)
    image = Image.open(image_path).convert("RGB")

    # Conversion de l'image PIL en base64
    buffered_output = io.BytesIO()
    image.save(buffered_output, format="PNG")
    generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
    current_progress = 100
    return jsonify({
        "generated_image": generated_base64,
        "mask_image": generated_base64
    })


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
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_path = find_random_file(image_extensions)
    image = Image.open(image_path).convert("RGB")
    # Conversion de l'image PIL en base64
    buffered_output = io.BytesIO()
    image.save(buffered_output, format="PNG")
    generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
    print(" Processus terminé avec succès.")
    current_progress = 100
    return jsonify({
        "generated_image": generated_base64
    })

@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_text_to_image_lora():
    global current_progress
    image_extensions = ['.png', '.jpg', '.jpeg']
    image_path = find_random_file(image_extensions)
    image = Image.open(image_path).convert("RGB")
    # Conversion de l'image PIL en base64
    buffered_output = io.BytesIO()
    image.save(buffered_output, format="PNG")
    generated_base64 = base64.b64encode(buffered_output.getvalue()).decode("utf-8")
    print(" Processus terminé avec succès.")
    current_progress = 100
    return jsonify({
        "generated_image": generated_base64
    })


# --- Route Animation ---
@app.route('/generate/text_to_animation', methods=['POST'])
def text_to_animation():
    global current_progress
    gif_extension = ['.gif']
    gif_path = find_random_file(gif_extension)
    generated_video_url = f"http://127.0.0.1:5005/{gif_path}"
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



if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)
