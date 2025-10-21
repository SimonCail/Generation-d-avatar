from transformers import AutoProcessor, CLIPSegForImageSegmentation
from PIL import Image
import torch
import torch.nn.functional as F

print("Chargement du processeur ClipSeg...")
processor = AutoProcessor.from_pretrained("CIDAS/clipseg-rd64-refined")
print("Chargement du modèle ClipSeg...")
model = CLIPSegForImageSegmentation.from_pretrained("CIDAS/clipseg-rd64-refined")

def generate_mask_from_prompt(image: Image.Image, mask_prompt: str) -> Image.Image:
    """
    Génère un masque de segmentation binaire à partir d'une image et d'un prompt textuel.
    """
    try:
        inputs = processor(
            text=[mask_prompt],
            images=[image],
            padding="max_length",
            return_tensors="pt",
        )

        print(f"Génération du masque pour le prompt : '{mask_prompt}'...")
        with torch.no_grad():
            outputs = model(**inputs)

        mask_logits = F.interpolate(outputs.logits.unsqueeze(1), size=image.size[::-1], mode="bilinear",
                                    align_corners=False)
        mask_logits = mask_logits.squeeze(1)

        threshold = 0.2
        mask_probs = torch.sigmoid(mask_logits)
        mask = (mask_probs > threshold).float() * 255

        mask_image = Image.fromarray(mask.cpu().numpy().astype("uint8")[0], mode='L')
        print("Masque généré avec succès.")

        return mask_image

    except Exception as e:
        print(f"Erreur lors de la génération du masque : {e}")
        return Image.new("L", image.size, 0)

