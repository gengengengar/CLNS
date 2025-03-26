import os           #os file handling
import h5py         #handle .h5 files
import numpy as np  #data transformation
import cv2          #video processing


def load_video_data(video_dir, max_frames):
    """
    Load video files from directory video_dir
    
    Return: List of video data
    """

    video_data = []
    frame_rate = None
    for video_file in os.listdir(video_dir):
        
        if video_file.endswith('.AVI'):
            print("Loading Video: ", video_file)
            video_path = os.path.join(video_dir, video_file)
            cap = cv2.VideoCapture(video_path) #open up video capture object
            frames = []
            frame_count = 0
            frame_rate = cap.get(cv2.CAP_PROP_FPS)
            while cap.isOpened() and frame_count < max_frames:               #go through frames
                ret, frame = cap.read()

                #until ret=False, aka until next frame can't be read successfully
                if not ret:                    
                    break
                frames.append(frame) #append frames to the list
                frame_count += 1
            cap.release()
            print("Number of frames: ", len(frames))
            video_data.append(frames)
    return video_data, frame_rate


#load h5 data into dictionary
def load_h5_data(h5_file):

    """
    Load data from h5 file
    
    Return: Dictionary of data
    """

    data = {}
    with h5py.File(h5_file, 'r') as f:
        for key in f.keys():
            data[key] = np.array(f[key])
    print(f"Type of data inside function: {type(data)}")  # Debugging statement

    return data

""" #test the loader with an AVI file
test_video_dir = './test'
video_data = load_video_data(test_video_dir, max_frames=500)
# Print the number of videos loaded and the number of frames in the first video
print(f"Number of videos loaded: {len(video_data)}")
if video_data:
    print(f"Number of frames in the first video: {len(video_data[0])}") """