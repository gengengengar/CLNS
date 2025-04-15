import cv2
from src.data.loader import load_video_data

#path to the video
test_video_dir = '/home/jkaatz/data/OF'

#load the video
frame_rate = load_video_data(test_video_dir, max_frames=500)

