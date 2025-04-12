import os
import cv2
import numpy as np
import h5py
import torch
import torchvision.transforms as T
import timm

# Load DINO Model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = timm.create_model("vit_small_patch16_224.dino", pretrained=True)
model.eval().to(device)

# Transformation with Aspect Ratio Handling
def preprocess_frame(frame):
    """Convert grayscale to RGB, resize while maintaining aspect ratio, and normalize."""
    frame = np.expand_dims(frame, axis=-1)  # Add dummy color channel
    frame = np.repeat(frame, 3, axis=-1)  # Convert grayscale to 3-channel RGB

    transform = T.Compose([
        T.ToPILImage(),
        T.Resize(224, interpolation=T.InterpolationMode.BICUBIC),  # Resizes the shortest side to 224, keeps aspect ratio
        T.CenterCrop((224, 224)),  # Ensures final shape is exactly 224x224
        T.ToTensor(),
        T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])

    return transform(frame)

def extract_features_from_frames(video_data):
    """Extract features from video frames using DINO."""
    features = []
    for frame in video_data:
        img_tensor = preprocess_frame(frame).unsqueeze(0).to(device)
        with torch.no_grad():
            feature = model.forward_features(img_tensor)
        features.append(feature.cpu().numpy())

    return np.array(features)

def process_h5_video(input_h5_file, output_h5_file):
    """Load video data from an HDF5 file, extract DINO features, and save them."""
    with h5py.File(input_h5_file, 'r') as f:
        video_data = f['video'][:]  # Load grayscale frames
        frame_rate = f.attrs['frame_rate']
    
    print(f"Loaded video data from {input_h5_file} with shape {video_data.shape}")

    # Extract DINO features
    print("Extracting features using DINO...")
    features = extract_features_from_frames(video_data)

    # Save features to HDF5
    with h5py.File(output_h5_file, 'w') as f:
        f.create_dataset('features', data=features)
        f.attrs['frame_rate'] = frame_rate  # Preserve frame rate

    print(f"Saved DINO features to {output_h5_file} with shape {features.shape}")

# Example usage
input_h5 = './test/video_data.h5'
output_h5 = './test/video_features.h5'
process_h5_video(input_h5, output_h5)
