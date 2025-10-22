import json
import os
from datetime import datetime

def save_generation_metadata(
    output_path: str,
    prompt: str,
    mode: str,
    seed: int,
    num_inference_steps: int,
    guidance_scale: float,
    style: str = "",
    extra: dict = None
):
    """
    Sauvegarde les métadonnées d'une génération (txt2img, img2img, etc.)
    à côté de l'image ou de la vidéo.
    """
    metadata = {
        "prompt": prompt,
        "mode": mode,
        "style": style,
        "seed": seed,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "timestamp": datetime.now().isoformat(),
        "image_path": output_path,
    }

    if extra:
        metadata.update(extra)

    json_path = output_path.replace(".png", ".json").replace(".mp4", ".json").replace(".gif", ".json")

    try:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        print(f" Métadonnées sauvegardées : {json_path}")
    except Exception as e:
        print(f" Erreur lors de la sauvegarde des métadonnées : {e}")
