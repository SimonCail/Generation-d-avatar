from flask import Flask, jsonify, request
from flask_cors import CORS
from src.components.dream_scene_function import dream_scene_inter_pos_neg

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

@app.route('/generate/text_to_image_interpolation', methods=['GET','POST'])
def generate_text_to_image_interpolation():
    # Ici, on lancerait la génération de la vidéo par interpolation entre deux prompts.
    # lance la méthode
    prompt = request.json.get("prompt") if request.is_json else request.args.get("prompt", "un tacos")

    dream_scene_inter_pos_neg(
        idx=0,
        scene={
            'start': 0,
            'end': 5,
            'prompt': prompt
        },
        out_fpath='output_video.mp4'
    )
    return jsonify(message='Génération de la vidéo par interpolation entre deux prompts lancée.')

@app.route('/generate/get_progress')
def get_progress():
    # On renvoie le pourcentage d'avancement de la génération.
    return jsonify(progress=42)

if __name__ == '__main__':
    # Lancement de l'application.
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)
