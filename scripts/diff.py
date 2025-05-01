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
video_data = load_video_to_array(video_path, target_resolution=(128, 128))
output_dir = PROJECT_ROOT / 'CLNS/outputs/plots'

print(f"Original video shape: {video_data.shape}")  # (T, H, W)

# Apply Gaussian blur before differencing
print("Applying Gaussian blur and frame differencing...")
video_data_blurred = np.array([
    cv2.GaussianBlur(frame, (3, 3), 0) for frame in video_data
])

# Frame differencing
diff_data = video_data_blurred[1:] - video_data_blurred[:-1]

# Optional: absolute difference
# diff_data = np.abs(diff_data)

# Normalize to [-1, 1]
max_val = np.max(np.abs(diff_data))
if max_val > 0:
    diff_data = diff_data / max_val

print(f"Diff video shape: {diff_data.shape}")
print(f"Diff min/max: {diff_data.min():.3f} / {diff_data.max():.3f}")

# ---- Visualization ----
n_samples = 5
for i in range(n_samples):
    frame = diff_data[i]
    plt.figure(figsize=(4, 4))
    plt.imshow(frame, cmap='gray')
    plt.title(f"Diff Frame {i}")
    plt.axis('off')
    plt.tight_layout()
    print(f"i have a fucking output path which is {output_dir}, so therefore I will savefig exactly there")
    plt.savefig(os.path.join(output_dir, f'frame_{i+1}_true_vs_pred.png'))
    plt.close()

