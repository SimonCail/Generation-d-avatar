from functools import lru_cache

import torch
import re
import os, json, hashlib
from src.components.dream_scene_function.utils.prompt_model_loader import get_promptist_model
from src.components.dream_scene_function.utils.cache_prompt import (
    load_prompt_from_cache, save_prompt_to_cache, memory_cache_lookup
)


# Modèle choisi
PROMPTIST_MODEL = "microsoft/Phi-3-mini-4k-instruct"

@torch.inference_mode()
@lru_cache(maxsize=200)
def enhance_prompt(prompt: str) -> str:
    """
    Améliore un prompt textuel (avec cache mémoire + disque).
    """
    tokenizer, model, device = get_promptist_model()

    # Vérifie cache mémoire
    cached = memory_cache_lookup(prompt)
    if cached:
        print(f" Prompt trouvé dans le cache mémoire.")
        return cached

    # Vérifie cache disque
    cached_disk = load_prompt_from_cache(prompt)
    if cached_disk:
        print(f" Prompt trouvé dans le cache disque.")
        memory_cache_lookup.cache_clear()
        memory_cache_lookup(prompt)
        return cached_disk

    # Sinon on génère le prompt amélioré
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
        max_new_tokens=40,
        temperature=0.6,
        top_p=0.8,
        do_sample=True
    )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    text = re.sub(r"You are.*?(?=\n|$)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"Rewrite.*?(?=\n|$)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"User prompt:.*?(?=\n|$)", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = text.strip()
    text = re.sub(r"\n+", " ", text)

    sentences = re.split(r'(?<=[.!?])\s+', text)
    if len(sentences) > 1 and not sentences[-1].endswith(('.', '!', '?')):
        text = " ".join(sentences[:-1])

    if "Output only the improved prompt" in text:
        text = text.split("Output only the improved prompt")[-1].strip()
    if len(text) < 10:
        text = prompt

    # Sauvegarde dans le cache
    save_prompt_to_cache(prompt, text)
    memory_cache_lookup.cache_clear()
    memory_cache_lookup(prompt)

    return text


def enhance_prompt_keywords(prompt: str) -> str:
    """
    Améliore un prompt via des mots-clés descriptifs (sans IA).
    """
    keywords = [
        "cinematic lighting",
        "ultra realistic",
        "high detail",
        "photographic composition",
        "depth of field",
        "soft shadows",
        "8k render"
    ]
    return f"{prompt}, " + ", ".join(keywords)
