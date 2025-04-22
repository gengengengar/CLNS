import os           #os file handling
import h5py         #handle .h5 files
import numpy as np  #data transformation
import cv2          #video processing

import torch        #Dataset creation
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image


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



# -----------------------------
# Dataset class for the autoencoder
# provide the h5 file for a mouse from which a dataset will be 
# created that is ready for training with pytorch
# -----------------------------
class VideoFrameDataset(Dataset):
    def __init__(self, h5_path, transform=None):
        self.transform = transform
        self.data = []

        with h5py.File(h5_path, 'r') as f:
            for behavior_key in f.keys():
                video = f[behavior_key][:]
                self.data.append(video)
        
        self.data = np.concatenate(self.data, axis=0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        frame = self.data[idx]
        frame = frame.astype(np.float32) / 255.0  # normalize to [0, 1]
        frame = np.expand_dims(frame, axis=0)  # shape: (1, H, W)

        if self.transform:
            frame = self.transform(frame)

        return torch.tensor(frame, dtype=torch.float32)

# -----------------------------
# Dataset class for the VAE for the calcium data
# -----------------------------
class CalciumImagingDataset(Dataset):
    def __init__(self, h5_path, time_steps=None, transform=None):
        """
        h5_path: path to the HDF5 file containing calcium imaging data
        time_steps: number of frames to load (optional)
        """
        self.transform = transform
        self.frames = []

        # Load and crop the data
        with h5py.File(h5_path, 'r') as f:
            if 'mov' not in f:
                raise KeyError("'mov' key not found in HDF5 file.")
            mov_data = f['mov'][:]

            # Optional: trim to a number of time steps
            if time_steps is not None:
                mov_data = mov_data[:time_steps]

            # Crop to region of interest (150x150 from (15,45))
            cropped = mov_data[:, 15:165, 45:195]  # Shape: (T, 150, 150)
            self.frames = cropped

        # Define preprocessing pipeline: resize to 128x128 and normalize to [0,1]
        self.transform = T.Compose([
            T.ToPILImage(),
            T.Resize((128, 128)),
            T.ToTensor(),  # Converts to [0,1] and shape (1, H, W)
        ])

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, idx):
        frame = self.frames[idx].astype(np.float32)

        # Normalize manually to [0,1] in case ToTensor doesn't suffice (already float32)
        if frame.max() > 0:
            frame /= frame.max()

        # Convert single-channel frame to PIL image (expects HxW or HxWx1)
        frame = self.transform(frame)

        return frame











""" #test the loader with an AVI file
test_video_dir = './test'
video_data = load_video_data(test_video_dir, max_frames=500)
# Print the number of videos loaded and the number of frames in the first video
print(f"Number of videos loaded: {len(video_data)}")
if video_data:
    print(f"Number of frames in the first video: {len(video_data[0])}") """