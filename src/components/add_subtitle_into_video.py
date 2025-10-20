from moviepy.video.tools.subtitles import SubtitlesClip
from moviepy.editor import TextClip, CompositeVideoClip, VideoFileClip
import os

def add_subtitle_into_video(video_fpath, subtitle_fpath, out_fpath, force=False):
    if not os.path.exists(out_fpath) or force:
        main_video = VideoFileClip(video_fpath)
        generator = lambda txt: TextClip(txt, font="arial", fontsize=50, color="white", method='caption', size=main_video.size)
        sub_clip = SubtitlesClip(subtitle_fpath, generator)

        result = CompositeVideoClip((main_video, sub_clip), size=main_video.size)
        result.write_videofile(out_fpath, fps=main_video.fps, temp_audiofile="temp-audio.m4a", remove_temp=True, codec="libx264", audio_codec="aac")
        print("Subtitles are succesfuly added")
    else:
        print("Subtitles are already added")