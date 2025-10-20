import base64
import io
import os
import uuid
import src.user_consts as consts

from flask import Flask, request, jsonify
from flask_cors import CORS

from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.models.lcmdiffusion_setting import LCMLora, LCMDiffusionSetting, DiffusionTask

# ==================================================================================
# --- Initialisation Globale du Modèle IA ---
# ==================================================================================
# Nous initialisons le modèle une seule fois au démarrage du serveur
# pour des performances optimales.
# L'instance 'model' sera réutilisée pour chaque requête.
# =ll
print("Initialisation du modèle IA (LCMTextToImage)...")
model = LCMTextToImage()


# Initialise le modèle avec les paramètres par défaut (non-LoRA)
# La fonction init() est "intelligente" et ne reconstruira le pipeline
# que si les paramètres (comme un LoRA) changent.
model.init(lcm_diffusion_setting=LCMDiffusionSetting())
print("Modèle IA prêt.")
# ==================================================================================


app = Flask(__name__)
CORS(app)  # Activez CORS pour votre application Flask


# Exemple d'une route GET.
@app.route('/api/connecter', methods=['GET'])
def connecter():
    # Se connecter ici à la base de données.
    # Implanter toutes les opérations sur la manipulation des données.
    return jsonify(message='La connexion est bien établie.')

@app.route('/test', methods=['GET'])
def test():
    return jsonify(message='Test réussi.')

# ==================================================================================
# DEBUT DE LA TÂCHE POUR L'ÉTUDIANT 3
# ==================================================================================
@app.route('/generate/text_to_image_lora', methods=['POST'])
def generate_text_to_image_lora():
    """
    Point de terminaison API pour la génération text2image avec un LoRA personnalisé.
    """
    # Génère un nom de fichier unique pour éviter les conflits
    lora_temp_path = f"temp_lora_{uuid.uuid4()}.safetensors"

    try:
        # 1. Récupérer les données JSON envoyées par le client (test_tabs.html)
        data = request.get_json()
        if not data:
            return jsonify(error="Aucune donnée JSON reçue"), 400

        safetensors_b64 = data.get('safetensors')
        prompt = data.get('prompt')
        style_key = data.get('style')  # Récupère la clé de style (ex: "anime")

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

        # 5. --- (VOTRE LOGIQUE DE GÉNÉRATION IA COMMENCE ICI) ---

        # 5a. Configurer le moteur IA pour utiliser ce fichier LoRA
        # Nous utilisons les classes de lcmdiffusion_setting.py

        lora_config = LCMLora(
            # Modèle de base sur lequel appliquer le LoRA.
            # "Lykon/dreamshaper-8" est une valeur par défaut populaire.
            base_model_id="Lykon/dreamshaper-8",

            # C'est la clé ! On passe le CHEMIN de notre fichier temporaire.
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

        # 5b. Initialiser le pipeline avec la nouvelle configuration
        # model.init() est intelligent et ne rechargera que ce qui a changé
        # (ici, il détectera le nouveau lora_id et reconstruira le pipeline)
        print("Configuration du pipeline LoRA...")
        model.init(lcm_diffusion_setting=settings)

        # 5c. Générer l'image
        print("Génération de l'image LoRA...")
        images = model.generate(lcm_diffusion_setting=settings)
        generated_image = images[0]  # Récupère la première image (type PIL.Image)
        print("Image générée !")

        # 5d. Convertir l'image (format PIL) en chaîne base64
        buffer = io.BytesIO()
        generated_image.save(buffer, format="PNG")
        generated_image_b64 = base64.b64encode(buffer.getvalue()).decode('utf-8')

        # 6. Renvoyer l'image générée au client
        return jsonify(generated_image=generated_image_b64)

    except Exception as e:
        print(f"Erreur majeure dans /generate/text_to_image_lora: {str(e)}")
        import traceback
        traceback.print_exc()  # Imprime la pile d'erreur complète pour le débogage
        return jsonify(error=str(e)), 500

    finally:
        # 7. Nettoyer le fichier LoRA temporaire (TRÈS IMPORTANT)
        # Ce bloc s'exécute TOUJOURS, même si une erreur se produit.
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
    # Si c'est une requête OPTIONS (vérification CORS), on renvoie OK
    if request.method == 'OPTIONS':
        return jsonify(success=True), 200

    # Pour POST ou GET, on renvoie une progression factice
    return jsonify(progress_value=50, status="running")

# ==================================================================================
# FIN DE LA TÂCHE POUR L'ÉTUDIANT 3
# ==================================================================================

if __name__ == '__main__':
    # Lancement de l'application.
    app.run(debug=True, host='0.0.0.0', port=5005)
