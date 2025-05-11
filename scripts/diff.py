import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# CLNS_DIR points to /home/jkaatz/project/CLNS
CLNS_DIR = PROJECT_ROOT / 'CLNS'
sys.path.insert(0, str(CLNS_DIR))
import h5py         #handle .h5 files
import numpy as np  #data transformation
import cv2          #video processing
from src.data.loader import load_video_to_array
import matplotlib.pyplot as plt
# Load video
video_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.AVI'
video_data = load_video_to_array(video_path, target_resolution=(128, 128), max_frames=100)
output_dir = PROJECT_ROOT / 'CLNS/outputs/plots'

print(f"Original video shape: {video_data.shape}")  # (T, H, W)
video_data = video_data.astype(np.float32)
# Set all values above a certain threshold to 0

# Apply Gaussian blur before differencing
print("Applying Gaussian blur and frame differencing...")
video_data_blurred = np.array([
    cv2.GaussianBlur(frame, (3, 3), 0) for frame in video_data
])

# Frame differencing

diff_data = np.abs(video_data[1:] - video_data[:-1])
diff_data[diff_data < 2] = 0
# Optional: absolute difference
# diff_data = np.abs(diff_data)

# Normalize to [-1, 1]
max_val = np.max(np.abs(diff_data))
if max_val > 0:
    diff_data = diff_data / max_val

print(f"Diff video shape: {diff_data.shape}")
print(f"Diff min/max: {diff_data.min():.3f} / {diff_data.max():.3f}")

# ---- Visualization ----
n_samples = 1
for i in range(n_samples):
    diff_frame = diff_data[i]
    original_frame_1 = video_data[i]
    original_frame_2 = video_data[i + 1]

    plt.figure(figsize=(12, 4))

    # Plot diff_data[i]
    plt.subplot(1, 3, 1)
    plt.imshow(diff_frame, cmap='gray')
    plt.title(f"Diff Frame {i}")
    plt.axis('off')

    # Plot video_data[i]
    plt.subplot(1, 3, 2)
    plt.imshow(original_frame_1, cmap='gray')
    plt.title(f"Original Frame {i}")
    plt.axis('off')

    # Plot video_data[i+1]
    plt.subplot(1, 3, 3)
    plt.imshow(original_frame_2, cmap='gray')
    plt.title(f"Original Frame {i+1}")
    plt.axis('off')

    plt.tight_layout()
    output_path = os.path.join(output_dir, f'frame_{i+1}_comparison.png')
    print(f"Saving plot to {output_path}")
    #plt.show()
    plt.savefig(output_path)
    plt.close()
