import os           #os file handling
import h5py         #handle .h5 files
import numpy as np  #data transformation
import cv2          #video processing


def load_video_data(video_dir, max_frames, output_h5_file='/home/jkaatz/project/CLNS/outputs/video_data/video_data.h5'):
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
            cap = cv2.VideoCapture(video_path)  # Open video capture object
            frames = []
            frame_count = 0
            frame_rate = cap.get(cv2.CAP_PROP_FPS)
            while cap.isOpened():  # Loop through frames
                ret, frame = cap.read()
                if not ret:  # Stop if no more frames
                    break
                if max_frames is not None and frame_count >= max_frames:  # Stop if max_frames is reached
                    break
                frames.append(frame)
                frame_count += 1
            cap.release()
            video_data.append(frames)


            print(f"frame rate: ",frame_rate)
            #turn the video into a numpy array
            video_data = np.array(video_data)
            print(f"shape: ",video_data.shape)
            print(f"removing the color channel")
            #remove the color channel
            video_data = np.mean(video_data, axis=-1)
            print(f"shape: ",video_data.shape)
            print("chop of the head")
            video_data = video_data[0]
            print(f"shape: ",video_data.shape)
        
    # Save the video data to an HDF5 file
    with h5py.File(output_h5_file, 'w') as f:
        f.create_dataset('video', data=video_data)
        f.attrs['frame_rate'] = frame_rate  # Save frame rate as an attribute

    print(f"Video data saved to {output_h5_file} with shape {video_data.shape}")
    return frame_rate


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