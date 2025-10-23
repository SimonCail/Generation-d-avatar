from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# Modèle choisi
PROMPTIST_MODEL = "microsoft/Phi-3-mini-4k-instruct"

# Init rapide
device = torch.device("cpu")#"cuda" if torch.cuda.is_available() else "cpu")
tokenizer = AutoTokenizer.from_pretrained(PROMPTIST_MODEL)
model = AutoModelForCausalLM.from_pretrained(PROMPTIST_MODEL, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
model.to(device)

def enhance_prompt(prompt: str) -> str:
    """
    Améliore un prompt textuel pour la génération d'images (Stable Diffusion / LCM).
    """
    system_prompt = (
        "You are an expert in prompt engineering for text-to-image generation. "
        "Rewrite the user's prompt to make it visually rich, cinematic, detailed, "
        "and realistic. Preserve meaning, but enhance lighting, composition, "
        "and descriptive adjectives. Output only the improved prompt."
    )

    full_prompt = f"<|user|>\n{system_prompt}\nUser prompt: {prompt}\n<|assistant|>"
    inputs = tokenizer(full_prompt, return_tensors="pt").to(device)

    outputs = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0.8,
        top_p=0.9,
        do_sample=True
    )

    enhanced = tokenizer.decode(outputs[0], skip_special_tokens=True)
    enhanced = enhanced.split("<|assistant|>")[-1].strip()
    return enhanced
