import os
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS
import torch
from diffusers import AnimateDiffPipeline, LCMScheduler, MotionAdapter
from diffusers.utils import export_to_gif
import base64
import user_consts as consts

app = Flask(__name__)
CORS(app)

pipeline_cache = {}


def load_pipeline():
    """Charge et configure le pipeline AnimateDiff sur le GPU."""
    if 'pipe_animate' in pipeline_cache:
        return pipeline_cache['pipe_animate']

    try:
        # Tente d'utiliser le GPU (cuda)
        device = "cuda"
        dtype = torch.float16

        adapter = MotionAdapter.from_pretrained("wangfuyun/AnimateLCM", torch_dtype=dtype)
        pipe_animate = AnimateDiffPipeline.from_pretrained(
            "emilianJR/epiCRealism",
            motion_adapter=adapter,
            torch_dtype=dtype
        )
        pipe_animate.scheduler = LCMScheduler.from_config(pipe_animate.scheduler.config, beta_schedule="linear")

        # Chargement des poids LoRA
        pipe_animate.load_lora_weights("wangfuyun/AnimateLCM",
                                       weight_name="AnimateLCM_sd15_t2v_lora.safetensors",
                                       adapter_name="lcm-lora")
        pipe_animate.set_adapters(["lcm-lora"], [0.8])

        # Optimisations pour la mémoire (utilisent 'accelerate' - résout votre problème initial)
        pipe_animate.enable_vae_slicing()
        pipe_animate.enable_model_cpu_offload()

        # Met le modèle en cache
        pipeline_cache['pipe_animate'] = pipe_animate
        print(f"Pipeline AnimateDiff chargé sur {device} avec offload CPU activé.")

        return pipe_animate

    except Exception as e:
        print(f"Erreur lors du chargement du pipeline : {e}")
        # En cas d'échec du chargement du pipeline, on renvoie None pour gérer l'erreur dans la route
        return None

# Exemple d'une route GET.
@app.route('/api/connecter', methods=['GET'])
def connecter():
    # Se connecter ici à la base de données.
    # Implanter toutes les opérations sur la manipulation des données.
    return jsonify(message='La connexion est bien établie.')

@app.route('/test', methods=['GET'])
def test():
    return jsonify(message='Test réussi.')

OUTPUT_DIR = "static/outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

@app.route('/generate/text_to_animation', methods=['POST'])
def text_to_animation():
    data = request.json
    print(data)
    prompt = data.get('prompt', '')
    style = data.get('style', '')

    pipe_animate = load_pipeline()
    if style != '':
        prompt = f"{prompt}, {consts.STYLES.get(style, '')}"
    print(prompt)
    output = pipe_animate(
        prompt= prompt,
        negative_prompt="bad quality, worse quality, low resolution",
        num_frames=16,
        guidance_scale=2.0,
        num_inference_steps=6,
        generator=torch.Generator("cuda").manual_seed(0), # cuda ou cpu
    )
    frames = output.frames[0]

    # sanitation simple du prompt pour le nom de fichier
    safe_prompt = ''.join(c if c.isalnum() else '_' for c in prompt)[:50]
    file_name = f"animatelcm_{safe_prompt}.gif"
    out_path = os.path.join(OUTPUT_DIR, file_name)
    export_to_gif(frames, out_path)

    generated_video_url = f"http://127.0.0.1:5005/{out_path}"

    # 7. Retour de l'animation encodée en JSON
    return jsonify({
        "generated_video": generated_video_url
    })

@app.route('/static/outputs/<path:filename>')
def serve_generated_video(filename):
    """Permet d’accéder à la vidéo depuis le navigateur"""
    """Permet d’accéder à la vidéo ou au GIF depuis le navigateur"""
    file_path = os.path.join(OUTPUT_DIR, filename)
    if filename.endswith('.gif'):
        return send_file(file_path, mimetype='image/gif')
    return send_file(file_path, mimetype='video/mp4')


if __name__ == '__main__':
    # Lancement de l'application.
    app.run(debug=True, host='0.0.0.0', port=5005)
