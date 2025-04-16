import os           #os file handling
import h5py         #handle .h5 files
import numpy as np  #data transformation
import cv2          #video processing


<<<<<<< HEAD
def load_video_data(video_dir, max_frames, output_h5_file='outputs/video_data/video_data.h5'):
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
=======
def load_mouse_video_data(mouse_dir, max_frames=None, output_h5_file=None, target_resolution=(256,256)):
    """
    Each mouse will have a folder "mouse_1/2/3..." 
    This function will take in the directory of a given mouse and ouput a single file
    containing all the relevant data
    
    Load all video files from a mouse directory and save the video data into a single HDF5 file.
    Each behavioral recording becomes a separate dataset.
    """
    if output_h5_file is None:
        mouse_name = os.path.basename(os.path.normpath(mouse_dir))
        output_h5_file = f'/home/jkaatz/project/CLNS/outputs/video_data/{mouse_name}.h5'

    with h5py.File(output_h5_file, 'w') as f:
        for behavior in os.listdir(mouse_dir):
            behavior_path = os.path.join(mouse_dir, behavior)
            if not os.path.isdir(behavior_path):
                continue

            for video_file in os.listdir(behavior_path):
                if video_file.endswith('.AVI'):
                    print(f"Loading video: {video_file}")
                    video_path = os.path.join(behavior_path, video_file)
                    cap = cv2.VideoCapture(video_path)

                    frames = []
                    frame_count = 0
                    frame_rate = cap.get(cv2.CAP_PROP_FPS)

                    while cap.isOpened():
                        ret, frame = cap.read()
                        if not ret or (max_frames and frame_count >= max_frames):
                            break
                        # Resize frame to target resolution
                        frame_resized = cv2.resize(frame, target_resolution)

                        # Convert to grayscale
                        gray_frame = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
                
                        # Store as uint8 for efficiency
                        frame_uint8 = gray_frame.astype('uint8')
                        if frame_count == 0:
                            print(f"Frame dimensions after processing: {frame_uint8.shape}")

                        frames.append(frame_uint8)
                        frame_count += 1
                    cap.release()

                    video_array = np.array(frames)
                    behavior_key = os.path.splitext(video_file)[0].split("_")[-1]  # DLB, EZM, etc.
                    #add some compression for the data set to avoid too large files for now..
                    f.create_dataset(behavior_key, data=video_array, compression="gzip", compression_opts=4)
                    f[behavior_key].attrs['frame_rate'] = frame_rate
                    print(f"Saved {behavior_key} with shape {video_array.shape} and fps {frame_rate}")

    print(f"All videos saved to {output_h5_file}")
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b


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