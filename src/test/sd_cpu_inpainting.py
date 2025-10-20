from diffusers.utils import load_image, make_image_grid
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline
from diffusers import LCMScheduler, StableDiffusionInpaintPipeline


init_image = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/inpaint.png")
mask_image = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/inpaint_mask.png")

pipeline = get_lcm_model_pipeline()
components = pipeline.components
intpainting_pipeline = StableDiffusionInpaintPipeline(**components).to("cpu")


prompt = "a black cat with glowing eyes, cute, adorable, disney, pixar, highly detailed, 8k"
negative_prompt = "bad anatomy, deformed, ugly, disfigured"

result_images = intpainting_pipeline(
    image=init_image,
    mask_image=mask_image,
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=4,
    guidance_scale=1,
    num_images_per_prompt=1,
).images

result_images[0].save("inpainting_result.png")