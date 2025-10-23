import os

PROJECT_PATH = r"/export/etu/simon.caillieret/Documents/generation_davatar"


IN_FOLDER = os.path.join(PROJECT_PATH, "in")

OUT_FOLDER = os.path.join(PROJECT_PATH, "out")
OUT_AUDIO_FOLDER = os.path.join(OUT_FOLDER, "audio")
OUT_AUDIO_TRANSCRIPTION_FOLDER = os.path.join(OUT_FOLDER, "transcription")
OUT_IMAGES_TRANSCRIPTION_FOLDER = os.path.join(OUT_FOLDER, "images")

IMAGE_EXAMPLE = os.path.join(IN_FOLDER, "dog_sitting.png")

FPS = 24 # frame per second

STYLES = {
    "anime": "anime, vibrant colors, big eyes, dynamic poses, energetic",
    "pixel_art": "pixelated, retro, 8-bit, blocky, video game style",
    "watercolor": "soft colors, fluid, light strokes, blended, artistic",
    "cyberpunk": "neon lights, futuristic, dystopian, dark, high-tech",
    "fantasy": "mythical, magical, creatures, enchanted, medieval",
    "surrealism": "dreamlike, bizarre, abstract, distorted, symbolic",
    "steampunk": "victorian, steam-powered, gears, mechanical, brass",
    "comic_book": "bold lines, bright colors, dynamic action, heavy ink",
    "impressionism": "soft brushstrokes, light, mood, atmospheric, color play",
    "minimalism": "simple, clean, few colors, abstract, geometric shapes"
}
