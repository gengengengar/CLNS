import os           #os file handling
import h5py         #handle .h5 files
import numpy as np  #data transformation
import cv2          #video processing


def load_video_data(video_dir):
    """
    Load video files from directory video_dir
    
    Return: List of video data
    """

    video_data = []
    for video_file in os.listdir(video_dir):
        if video_file.endswith('.avi')