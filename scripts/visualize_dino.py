import h5py
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.decomposition import PCA

def load_video_frames(video_h5_file):
    """Load the original grayscale video frames."""
    with h5py.File(video_h5_file, 'r') as f:
        video_frames = f['video'][:]  # Assuming shape (num_frames, H, W)
    return video_frames

def load_dino_features(feature_h5_file):
    """Load the extracted DINO features."""
    with h5py.File(feature_h5_file, 'r') as f:
        features = f['features'][:]  # Assuming shape (num_frames, 1, 197, 384)
    return features

def visualize_frames_with_features(video_h5_file, feature_h5_file, frame_indices=[0, 100, 200]):
    """Visualize original frames and corresponding DINO feature maps side by side."""
    
    # Load video frames and DINO features
    video_frames = load_video_frames(video_h5_file)  # (500, 480, 640)
    features = load_dino_features(feature_h5_file)  # (500, 1, 197, 384)
    
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))

    for i, frame_idx in enumerate(frame_indices):
        # Get original frame
        original_frame = video_frames[frame_idx]  # Shape (480, 640)

        # Extract DINO features
        feature_map = features[frame_idx, 0]  # Shape (197, 384)

        # Remove CLS token (first token), leaving 196 patches
        feature_map = feature_map[1:, :]  # Shape (196, 384)

        # Reshape into 14x14 spatial grid
        feature_map = feature_map.reshape(14, 14, -1)  # Shape (14, 14, 384)

        # Reduce feature map dimensionality using PCA (384 → 1)
        pca = PCA(n_components=1)
        reduced_feature_map = pca.fit_transform(feature_map.reshape(-1, 384)).reshape(14, 14)

        # Plot original frame (left column)
        axes[i, 0].imshow(original_frame, cmap='gray')
        axes[i, 0].set_title(f"Original Frame {frame_idx}")
        axes[i, 0].axis('off')

        # Plot DINO feature map (right column)
        axes[i, 1].imshow(reduced_feature_map, cmap='viridis')
        axes[i, 1].set_title(f"DINO Features {frame_idx}")
        axes[i, 1].axis('off')

    plt.tight_layout()
    plt.show()

# Example usage
video_h5 = './test/video_data.h5'
feature_h5 = './test/video_features.h5'
visualize_frames_with_features(video_h5, feature_h5)
