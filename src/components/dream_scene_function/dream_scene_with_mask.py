from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from diffusers import StableDiffusionInpaintPipeline
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
import src.user_consts as consts
import PIL

from PIL import Image

def generate_inpainted_image(prompt: str, init_image: Image, mask_image: Image, style: str) -> Image:
    """
    Generates an inpainted image based on the initial image, mask, and style.

    Args:
        prompt (str): The textual prompt to guide the inpainting.
        init_image (PIL.Image): The initial image to inpaint.
        mask_image (PIL.Image): The binary mask indicating regions to inpaint.
        style (str): The style to apply during inpainting.

    Returns:
        PIL.Image: The resulting inpainted image.
    """
    pipeline = get_lcm_model_pipeline()
    style_description = consts.STYLES.get(style, style)
    full_prompt = f"{prompt}, {style_description}"

    components = pipeline.components
    inpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")

    result_images = inpainting_pipeline(
        image=init_image,
        mask_image=mask_image,
        prompt=full_prompt,
        negative_prompt="bad anatomy, deformed, ugly, disfigured, blurry",
        num_inference_steps=3,
        guidance_scale=1.0,
        num_images_per_prompt=1,
    )
    inpainted_image = result_images.images[0]
    return inpainted_image
