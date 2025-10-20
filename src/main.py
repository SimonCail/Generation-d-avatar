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
    # Récupère les données depuis JSON, sinon depuis le formulaire (submit) ou les query params
    if request.is_json:
        body = request.get_json()
    else:
        body = request.form if request.form else request.args

    prompt = body.get("prompt", "un tacos")
    fmt = body.get("format", "blob")
    print(prompt, fmt)

    out_fpath = 'out/interpolation_prompt_pos_neg.mp4'

    # Génération de la scène par interpolation entre prompts positifs et négatifs
    dream_scene_inter_pos_neg(
        idx=0,
        scene={
            'start': 0,
            'end': 8,
            'text': prompt
        },
        out_fpath=out_fpath
    )

    if fmt == 'base64':
        import base64, os
        if not os.path.exists(out_fpath):
            return jsonify(message='Fichier non trouvé.', ok=False), 404
        with open(out_fpath, 'rb') as f:
            data_b64 = base64.b64encode(f.read()).decode('ascii')
        return jsonify(filename=os.path.basename(out_fpath), file=data_b64)
    else:
        from flask import send_file
        return send_file(out_fpath, mimetype='video/mp4', as_attachment=False)

@app.route('/generate/get_progress')
def get_progress():
    # On renvoie le pourcentage d'avancement de la génération.
    return jsonify(progress=42)

if __name__ == '__main__':
    # Lancement de l'application.
    app.run(debug=True, host='0.0.0.0', port=5005, use_reloader=False)
