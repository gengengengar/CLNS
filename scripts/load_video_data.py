from src.data.loader import load_mouse_video_data

# Path to the directory for mouse_1
mouse_dir = "/home/jkaatz/data/mouse_1"

# add a specific dir and file name if wanted
output_h5_path = "/home/jkaatz/project/CLNS/outputs/video_data/mouse_1.h5"

# number of frames to be processed can be capped here
# for testing purposes 
# don't pass this for full video handling 
max_frames = None  # adjust as needed




# load_mouse_video_data(mouse_dir, max_frames, output_h5_path)
load_mouse_video_data(mouse_dir, max_frames)
