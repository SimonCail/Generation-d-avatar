from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage

model = LCMTextToImage()
model.init()
lcm_diffusion_setting = LCMDiffusionSetting()
lcm_diffusion_setting.prompt = "a cat in a garden"
result = model.generate(lcm_diffusion_setting=lcm_diffusion_setting)
image = result[0]
image.save("test.png")

