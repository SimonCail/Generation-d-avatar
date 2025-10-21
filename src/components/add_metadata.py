from PIL import Image
from PIL.PngImagePlugin import PngInfo
import os


def ajouter_metadonnee(chemin_image, parametres_texte):
    """
    Ajoute un bloc de texte contenant les paramètres de génération à une image PNG.
    """
    try:
        # 1. Ouvrir l'image
        img = Image.open(chemin_image)

        # 2. Créer l'objet PngInfo pour les métadonnées
        metadata = PngInfo()

        # Clé standard pour les paramètres de génération
        CLE_PARAMETRES = "parameters"

        # 3. Ajouter la paire clé:valeur à l'objet metadata
        metadata.add_text(CLE_PARAMETRES, parametres_texte)

        file_name = os.path.basename(chemin_image)
        chemin_sortie = os.path.join("../static/metadata_images/",file_name)
        os.makedirs(os.path.dirname(chemin_sortie), exist_ok=True)

        img.save(chemin_sortie, "png", pnginfo=metadata)

    except Exception as e:
        print(f"Une erreur s'est produite : {e}")

# --- Exemple d'utilisation ---
if __name__ == "__main__":
    parametres_generation = """
    Prompt : A cinematic, close-up portrait of a fierce cyber-samurai warrior, illuminated by neon city lights, highly detailed, sharp focus, 8k.
    Negative prompt: low resolution, blurry, deformed, worst quality, noise, signature, watermark, logo.
    Steps: 28, Sampler: Euler A, CFG scale: 8.5, Seed: 147258369, Size: 768x512, Model: sd_v1.5, Lora: <lora:cyberpunk_style:0.75>, Clip Skip: 2, ENHANCEMENT: VAE (Automatic)
    """
    # Remplacez par votre chemin réel et assurez-vous que l'image existe
    chemin_img_png = "../static/outputs/image_1.png"

    ajouter_metadonnee(chemin_img_png, parametres_generation.strip())