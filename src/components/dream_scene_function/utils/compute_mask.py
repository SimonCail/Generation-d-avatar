import hashlib
import base64
import io
import numpy as np
from PIL import Image, ImageFilter

def compute_mask_hash(mask_base64: str, size=(64, 64)) -> str:
    """
    Retourne un hash robuste pour un masque :
      - converti en niveaux de gris
      - redimensionné
      - flouté légèrement pour lisser les petites variations
    """
    try:
        mask = Image.open(io.BytesIO(base64.b64decode(mask_base64))).convert("L")

        # Je reduis la taille + flou léger pour tolérer les petites différences
        mask_small = mask.resize(size, Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(1))

        # Conversion binaire 0/1
        arr = np.array(mask_small)
        binary = (arr > 128).astype(np.uint8)

        # On récupère le hash pour la version binaire
        digest = hashlib.sha256(binary.tobytes()).hexdigest()
        return digest
    except Exception as e:
        print(f"[WARN] Erreur lors du calcul du hash de masque : {e}")
        return "mask_hash_error"
