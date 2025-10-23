import os
from PIL import Image, ImageSequence
from diffusers.utils import export_to_gif

from src.user_consts import PROJECT_PATH

CHEMIN_FILIGRANE = os.path.join(PROJECT_PATH,"src/static/filigrane.png")

def ajouter_filigrane_frame(image_generee):
    try:
        # Redimensionner le filigrane (si nécessaire) ---
        # Exemple : Redimensionner le filigrane à 20% de la largeur de l'image de base
        filigrane = Image.open(CHEMIN_FILIGRANE).convert("RGBA")
        largeur_base, hauteur_base = image_generee.size
        largeur_filigrane_cible = int(largeur_base * 0.2)
        ratio_redimensionnement = largeur_filigrane_cible / filigrane.size[0]

        filigrane = filigrane.resize((
            largeur_filigrane_cible,
            int(filigrane.size[1] * ratio_redimensionnement)
        ))

        # 2. Déterminer la position (Coin Inférieur Droit avec une marge)
        marge = 20  # Marge en pixels
        largeur_f, hauteur_f = filigrane.size

        # Calculer la position x, y pour le coin inférieur droit
        position_x = largeur_base - largeur_f - marge
        position_y = hauteur_base - hauteur_f - marge

        # 3. Superposition (Collage)
        # Utiliser la méthode `paste` avec le filigrane comme masque
        # pour gérer la transparence (le canal alpha)
        image_generee.paste(filigrane, (position_x, position_y), filigrane)
        return image_generee

    except FileNotFoundError as e:
        print(f"Erreur : Un des fichiers n'a pas été trouvé :{e}")
    except Exception as e:
        print(f"Une erreur s'est produite : {e}")

def ajouter_filigrane_image(chemin_image):
    image_generee = Image.open(chemin_image).convert("RGBA")
    image_avec_filigrane = ajouter_filigrane_frame(image_generee)
    image_avec_filigrane.save(chemin_image)

def ajouter_filigrane_gif(chemin_gif):

    gif = Image.open(chemin_gif)
    frames_modifiees = []

    # Itérer sur chaque frame du GIF
    for frame in ImageSequence.Iterator(gif):
        # Convertir la frame pour la superposition (si nécessaire)
        frame = frame.convert("RGBA")
        # Appliquer la fonction d'ajout de filigrane (celle qu'on a codée)
        frame_avec_filigrane = ajouter_filigrane_frame(frame)
        frames_modifiees.append(frame_avec_filigrane)
    export_to_gif(frames_modifiees, chemin_gif)

#if __name__ == "__main__":

    #Ajouter filigrane à une image
    #chemin_img = "../static/outputs/image_1.png"
    #ajouter_filigrane_image(chemin_img)

    # Ajouter filigrane à un gif animé
    #chemin_gif = "../static/outputs/animatelcm1.gif"
    #ajouter_filigrane_gif(chemin_gif)

