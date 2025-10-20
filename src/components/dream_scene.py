from diffusers import StableDiffusionPipeline, StableDiffusionInpaintPipeline

from lib.fastsdcpu.models.lcmdiffusion_setting import LCMDiffusionSetting
from lib.fastsdcpu.lcm_text_to_image import LCMTextToImage
from lib.fastsdcpu.pipelines.lcm import get_lcm_model_pipeline, get_image_to_image_pipeline
from src.components.create_video_from_images import create_video_from_list_of_images, combine_multiple_mp4_files

import json
import os
import src.user_consts as consts
import PIL
import torch
from src.components.dream_scene_function import (
    dream_scene_inter_one_prompt,
    dream_scene_interpolation_two_prompt,
    dream_scene_inter_pos_neg,
    dream_scene_txt_two_image,
    dream_scene_img_two_image,
    dream_scene_with_mask,
)

METHODES = {
    1: ("Text2Image", dream_scene_txt_two_image),
    2: ("Image2Image", dream_scene_img_two_image),
    3: ("Inpainting", dream_scene_with_mask),
    4: ("Interpolation entre deux prompts", dream_scene_interpolation_two_prompt),
    5: ("Interpolation entre un prompt", dream_scene_inter_one_prompt),
    6: ("Prompt positif/négatif avec interpolation", dream_scene_inter_pos_neg),
}



def dream_all_scenes(audio_transcription_json_filepath, output_dir, force):
    """
    Genere des scènes vidéo pour chaque segment dans le fichier JSON de transcription audio.

    Args:
        audio_transcription_json_filepath:
        output_dir:
        force:

    Returns:
        None

    """
    model = LCMTextToImage()
    model.init()
    lcm_diffusion_setting = LCMDiffusionSetting()
    with open(audio_transcription_json_filepath) as f:
        timings = json.load(f)
    whisper_seg = timings['segments']
    prompt_starts = [{k: rec[k] for k in ('start', 'end', 'text')} for rec in whisper_seg]

    # === MENU DE SÉLECTION DE MÉTHODE ===
    print("\n=== MENU : Choisissez la méthode de génération ===")
    for key, (nom, _) in METHODES.items():
        print(f"{key}. {nom}")
    print("0. Quitter")

    try:
        choix = int(input("\nEntrez le numéro de la méthode : "))
        if choix == 0:
            print("Annulé.")
            return
        if choix not in METHODES:
            print("Choix invalide.")
            return
    except ValueError:
        print("Entrée invalide.")
        return

    nom_methode, fonction_dream_scene = METHODES[choix]
    print(f"\n Méthode sélectionnée : {nom_methode}\n")

    list_of_gifs = []
    for idx, scene in enumerate(prompt_starts):
        print("--", idx)
        print(scene)
        out_fpath = os.path.join(output_dir, f"scene{idx}_{scene['start']}_{scene['end']}.mp4")
        list_of_gifs.append(out_fpath)

        if not os.path.exists(out_fpath) or force:
            fonction_dream_scene(idx, scene, out_fpath)
        else:
            print(f"[SKIP] Scene id {idx} already exists")

    # Combinaison finale
    out_fpath = os.path.join(output_dir, "combined.mp4")
    if not os.path.exists(out_fpath) or force:
        combine_multiple_mp4_files(list_of_gifs, out_fpath)

