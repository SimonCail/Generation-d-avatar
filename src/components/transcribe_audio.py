
import os
import subprocess
import glob
from pathlib import Path


def transcribe_audio(audio_fpath, output_dir, force):
    video_name = Path(audio_fpath).stem
    out_paths = glob.glob(os.path.join(output_dir, video_name+".srt"))
    if len(out_paths)==0 or force:
        outv = subprocess.run([
            'whisper',
            audio_fpath,
            '--language French'
            '--model large',
            '--output_dir', output_dir
            ],
            stdout=subprocess.PIPE
            ).stdout.decode('utf-8')
        print("Audio transcription successful!")
    else:
        print("Audio transcription already exists!")
    #return float(outv.strip())


## we suppose that there are mp3 files in 'audio_dir'
#def transcribe_audio_for_all_video_chunks(audio_dir, output_dir):
#    for audio_fpath in glob.glob(os.path.join(audio_dir, "*.mp3")):
#        transcribe_audio(audio_fpath, output_dir)

