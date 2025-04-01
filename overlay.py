import h5py
import numpy as np
import matplotlib.pyplot as plt
import cv2
from sklearn.decomposition import PCA
from scipy.ndimage import zoom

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

def overlay_features_on_frame(original_frame, feature_map, target_shape):
    """
    Rescale the DINO feature map to the original frame's shape and overlay.
    """
    # Remove CLS token (first token) from the feature map
    feature_map = feature_map[1:, :]  # Shape (196, 384)

    # Reshape into 14x14 grid
    feature_map = feature_map.reshape(14, 14, -1)  # Shape (14, 14, 384)

    # Reduce feature map dimensionality using PCA (384 → 1 channel)
    pca = PCA(n_components=1)
    reduced_feature_map = pca.fit_transform(feature_map.reshape(-1, 384)).reshape(14, 14)

    # Rescale the reduced feature map to the original frame's size
    rescaled_feature_map = zoom(reduced_feature_map, (target_shape[0] / reduced_feature_map.shape[0], target_shape[1] / reduced_feature_map.shape[1]), order=1)

    # Normalize the rescaled feature map to [0, 1] for visualization
    rescaled_feature_map = (rescaled_feature_map - np.min(rescaled_feature_map)) / (np.max(rescaled_feature_map) - np.min(rescaled_feature_map))

    # Apply a colormap (e.g., viridis) to the feature map for better visualization
    feature_map_colored = plt.cm.viridis(rescaled_feature_map)[:, :, :3]  # Get RGB version of colormap

    # Resize the colored feature map to match the size of the original grayscale frame (now has 3 channels)
    feature_map_colored_resized = cv2.resize(feature_map_colored, (target_shape[1], target_shape[0]))

    # Ensure the original frame is in uint8 before color conversion
    original_frame = np.uint8(original_frame * 255)  # Convert from [0, 1] to [0, 255] range

    # Convert the original grayscale frame to RGB by repeating the grayscale values across all 3 channels
    original_frame_rgb = cv2.cvtColor(original_frame, cv2.COLOR_GRAY2RGB)

    # Blend the feature map with the original frame using alpha blending
    alpha = 0.6  # Transparency factor
    blended_frame = cv2.addWeighted(original_frame_rgb, 1 - alpha, (feature_map_colored_resized * 255).astype(np.uint8), alpha, 0)

    return blended_frame


def visualize_frames_with_overlay(video_h5_file, feature_h5_file, frame_indices=[0, 100, 200]):
    """Visualize original frames with DINO feature overlay."""
    
    # Load video frames and DINO features
    video_frames = load_video_frames(video_h5_file)  # (500, 480, 640)
    features = load_dino_features(feature_h5_file)  # (500, 1, 197, 384)
    
    fig, axes = plt.subplots(3, 2, figsize=(10, 12))

    for i, frame_idx in enumerate(frame_indices):
        # Get original frame
        original_frame = video_frames[frame_idx]  # Shape (480, 640)

        # Extract DINO features for the frame
        feature_map = features[frame_idx, 0]  # Shape (197, 384)

        # Overlay DINO features on the original frame
        blended_frame = overlay_features_on_frame(original_frame, feature_map, original_frame.shape)

        # Plot original frame (left column)
        axes[i, 0].imshow(original_frame, cmap='gray')
        axes[i, 0].set_title(f"Original Frame {frame_idx}")
        axes[i, 0].axis('off')

        # Plot the blended frame with DINO feature overlay (right column)
        axes[i, 1].imshow(blended_frame)
        axes[i, 1].set_title(f"Overlayed Features {frame_idx}")
        axes[i, 1].axis('off')

    plt.tight_layout()
    plt.show()

# Example usage
video_h5 = './test/video_data.h5'
feature_h5 = './test/video_features.h5'
visualize_frames_with_overlay(video_h5, feature_h5)
