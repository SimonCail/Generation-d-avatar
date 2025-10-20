# https://www.geeksforgeeks.org/python/convert-audio-to-video-using-static-images-in-python/

from PIL import Image
import os
import imageio
import imageio.v3 as iio
import numpy as np
from moviepy.editor import VideoFileClip, concatenate_videoclips



def create_video_from_list_of_images(list_of_images, audio_length, out_fpath):
    duration = audio_length / len(list_of_images)
    imageio.mimsave(out_fpath, list_of_images, fps=1/duration)


def create_video_from_images_dir(images_dir, audio_length, out_fpath):
    list_of_images = []
    for image_file in os.listdir(images_dir):
        if image_file.endswith('.png') or image_file.endswith('.jpg'):
            image_path = os.path.join(images_dir, image_file)
            image = Image.open(image_path)
            list_of_images.append(image)
    create_video_from_list_of_images(list_of_images, audio_length, out_fpath)


def combine_multiple_mp4_files(list_of_mp4, out_fpath):
    #frames = np.vstack([iio.imread(mp4_path) for mp4_path in list_of_mp4])

    ## get duration each frame is displayed
    #duration = 0
    #for mp4 in list_of_mp4:
    #    duration += iio.immeta(mp4)["duration"]

    #iio.imwrite(out_fpath, frames)


    # Read files
    vids = [VideoFileClip(fpath) for fpath in list_of_mp4]

    # Concat them
    final = concatenate_videoclips(vids)

    # Write output to the file
    final.write_videofile(out_fpath)
