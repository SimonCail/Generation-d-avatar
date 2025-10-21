from transformers import AutoProcessor, AutoModelForSemanticSegmentation
from PIL import Image
import torch
import torch.nn.functional as F

# --- Initialisation Globale des Modèles ---
# Charge les modèles une seule fois pour de meilleures performances.
print("Chargement du processeur ClipSeg...")
processor = AutoProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
print("Chargement du modèle ClipSeg...")
model = AutoModelForSemanticSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")


def generate_mask_from_prompt(image: Image.Image, mask_prompt: str) -> Image.Image:
    """
    Génère un masque de segmentation binaire à partir d'une image et d'un prompt textuel.

    Args:
        image (Image.Image): L'image d'entrée (format PIL).
        mask_prompt (str): La description textuelle de l'objet à masquer (ex: "a cat", "the eyes").

    Returns:
        Image.Image: Le masque généré (format PIL, mode 'L' - niveaux de gris).
                     Les zones blanches correspondent à l'objet détecté.
    """
    try:
        # Prépare les entrées pour le modèle
        inputs = processor(
            text=[mask_prompt],
            images=[image],
            padding="max_length",
            return_tensors="pt",
        )

        print(f"Génération du masque pour le prompt : '{mask_prompt}'...")
        # Prédiction du modèle
        with torch.no_grad():
            outputs = model(**inputs)

        # Redimensionne le masque à la taille de l'image originale
        mask_logits = F.interpolate(outputs.logits.unsqueeze(1), size=image.size[::-1], mode="bilinear",
                                    align_corners=False)
        mask_logits = mask_logits.squeeze(1)

        # Applique une sigmoïde pour obtenir des probabilités, puis binarise le masque
        # Le seuil (threshold) peut être ajusté pour être plus ou moins strict.
        threshold = 0.5
        mask_probs = torch.sigmoid(mask_logits)
        mask = (mask_probs > threshold).float() * 255

        # Conversion en image PIL en niveaux de gris (8-bit)
        mask_image = Image.fromarray(mask.cpu().numpy().astype("uint8")[0], mode='L')
        print("Masque généré avec succès.")

        return mask_image

    except Exception as e:
        print(f"Erreur lors de la génération du masque : {e}")
        # Retourne une image noire en cas d'erreur
        return Image.new("L", image.size, 0)

