from moviepy.editor import VideoFileClip
import os
def extract_audio_from_video(mp4_file, mp3_file, force=False):
    if not os.path.exists(mp3_file) or force:
        # Load the video clip
        video_clip = VideoFileClip(mp4_file)
        # Extract the audio from the video clip
        audio_clip = video_clip.audio
        # Write the audio to a separate file
        audio_clip.write_audiofile(mp3_file)
        # Close the video and audio clips
        audio_clip.close()
        video_clip.close()
        print("Audio extraction successful!")
    else:
        print("Audio file already exists!")

## Define the input video file and output audio file
#project_path = "/Users/narinik/Mirror/workspace/fastsdcpu"
#mp4_file = os.path.join(project_path, "in", "napoleon_short.mp4")
#mp3_file = os.path.join(project_path, "in", "napoleon.mp3")



