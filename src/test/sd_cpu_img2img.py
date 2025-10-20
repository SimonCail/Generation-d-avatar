from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline
from diffusers.utils import load_image, make_image_grid

init_image = load_image("https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/inpaint.png")

pipeline = get_lcm_model_pipeline()
img_to_img_pipeline = get_image_to_image_pipeline(pipeline)

prompt = "a black cat with glowing eyes, cute, adorable, disney, pixar, highly detailed, 8k"
negative_prompt = "bad anatomy, deformed, ugly, disfigured"

result_images = img_to_img_pipeline(
    image=init_image,
    prompt=prompt,
    negative_prompt=negative_prompt,
    num_inference_steps=4,
    guidance_scale=1,
    num_images_per_prompt=1,
).images

result_images[0].save("img2img_result.png")