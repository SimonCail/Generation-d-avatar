# https://www.geeksforgeeks.org/python/convert-audio-to-video-using-static-images-in-python/

from mutagen.mp3 import MP3
import os
from moviepy import editor



def create_video_mp4(audio_path, gif_path, video_path, force=False):
    if not os.path.exists(video_path) or force:
        audio = MP3(audio_path)
        audio_length = audio.info.length
        print("duration", audio_length)
        print(gif_path)
        video = editor.VideoFileClip(gif_path)
        audio = editor.AudioFileClip(audio_path)
        final_video = video.set_audio(audio)
        final_video.write_videofile(filename=video_path, audio_codec="aac")
    else:
        print("Video mp4 already exists")