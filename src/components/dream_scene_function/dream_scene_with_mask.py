from diffusers import StableDiffusionInpaintPipeline
import PIL
from PIL import Image
from typing import List


def generate_inpainted_image(
        prompt: str,
        init_image: Image,
        mask_image: Image,
        style: str,
        inpainting_pipeline: StableDiffusionInpaintPipeline  # <-- On reçoit le pipeline en paramètre
) -> List[Image]:
    """
    Generates 4 inpainted images using a pre-loaded pipeline.
    """
    print(f"Génération de 4 images inpainting pour : {prompt}, {style}")

    result_images = inpainting_pipeline(
        image=init_image,
        mask_image=mask_image,
        prompt=f"{prompt}, {style}",
        negative_prompt="bad anatomy, deformed, ugly, disfigured, blurry",
        num_inference_steps=3,
        guidance_scale=1.0,
        num_images_per_prompt=4,
    )

    return result_images.images