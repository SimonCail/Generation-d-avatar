import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from functools import lru_cache

PROMPTIST_MODEL = "microsoft/Phi-3-mini-4k-instruct"

# === Fonction de chargement du modèle Promptist avec cache ===
@lru_cache(maxsize=1)
def get_promptist_model():
    """
    Charge le modèle Phi-3-mini et le met en cache mémoire.
    Retourne (tokenizer, model, device).
    """
    print("Chargement du modèle Phi-3-mini-4k-instruct")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(PROMPTIST_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        PROMPTIST_MODEL,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
    )
    model.to(device)
    model.eval()

    print(f" Modèle chargé sur {device}.")
    return tokenizer, model, device
