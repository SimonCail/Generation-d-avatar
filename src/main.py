

import os
import src.user_consts as consts

from src.components.transcribe_audio import transcribe_audio
from src.components.extract_audio_from_video import extract_audio_from_video
from src.components.dream_scene import dream_all_scenes


from src.components.add_audio_into_video import create_video_mp4
from src.components.add_subtitle_into_video import add_subtitle_into_video


if __name__ == "__main__":
    os.makedirs(consts.OUT_AUDIO_FOLDER, exist_ok=True)
    os.makedirs(consts.OUT_AUDIO_TRANSCRIPTION_FOLDER, exist_ok=True)
    os.makedirs(consts.OUT_IMAGES_TRANSCRIPTION_FOLDER, exist_ok=True)


    # ===========================
    # INPUT
    # ===========================
    video_name = "NAPOLEON_1er" # << the name of the video without file extension, located in the folder 'in'

    mp4_file = os.path.join(consts.IN_FOLDER, video_name+".mp4")
    mp3_file = os.path.join(consts.OUT_AUDIO_FOLDER, video_name+".mp3")
    force = False

    # ===========================
    # STEP 1: audio extraction
    # ===========================
    extract_audio_from_video(mp4_file, mp3_file, force)

    # ===========================
    # STEP 2: audio transcription
    # ===========================
    output_dir = consts.OUT_AUDIO_TRANSCRIPTION_FOLDER
    transcribe_audio(mp3_file, output_dir, force)

    # ===========================
    # STEP 3: dream scene
    # ===========================
    in_dir = consts.OUT_AUDIO_TRANSCRIPTION_FOLDER
    output_dir = consts.OUT_IMAGES_TRANSCRIPTION_FOLDER
    whisper_seg_fpath = os.path.join(in_dir, video_name+".json")
    dream_all_scenes(whisper_seg_fpath, output_dir, force) # << TODO

    # ===========================
    # STEP 4: mp4
    # ===========================
    mp3_file = os.path.join(consts.OUT_AUDIO_FOLDER, video_name + ".mp3")
    mp4_path = os.path.join(output_dir, "combined.mp4")
    video_path = os.path.join(consts.OUT_FOLDER, video_name+".mp4")
    create_video_mp4(mp3_file, mp4_path, video_path, force=True)

    # ===========================
    # STEP 5: subtitle
    # ===========================
    video_fpath = os.path.join(consts.OUT_FOLDER, video_name + ".mp4")
    subtitle_fpath = os.path.join(consts.OUT_AUDIO_TRANSCRIPTION_FOLDER, video_name+".srt")
    out_fpath = os.path.join(consts.OUT_FOLDER, video_name+"_with_subtitles.mp4")
    add_subtitle_into_video(video_fpath, subtitle_fpath, out_fpath, force=True)