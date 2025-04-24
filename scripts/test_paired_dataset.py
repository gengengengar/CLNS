import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))  # Add the project root to the system path
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from src.data.loader import CaVideoPairedDataset  # adjust import if needed

# Paths to your HDF5 files
ca_h5_path = PROJECT_ROOT / 'ID631_20230729_OF/ID631_20230729_OF.h5'
video_h5_path = PROJECT_ROOT / 'CLNS/outputs/video_data/mouse_1.h5'

# Optional: if video is recorded at 2x the framerate of calcium
# This assumes: for each calcium frame, the corresponding video frame is at idx*2
downsample_video = True

# If you're testing, pick a small number of time steps
num_time_steps = 100

# Load dataset
dataset = CaVideoPairedDataset(
    ca_h5_path=ca_h5_path,
    video_h5_path=video_h5_path,
    time_steps=num_time_steps,
)

# Optional: downsample video inside the dataset manually
if downsample_video:
    dataset.video_frames = dataset.video_frames[::2]
    assert len(dataset.ca_frames) == len(dataset.video_frames), \
        f"Mismatch: {len(dataset.ca_frames)} CA vs {len(dataset.video_frames)} Video"

# Create DataLoader
loader = DataLoader(dataset, batch_size=1, shuffle=False)

# Visualize a few samples
for i, (ca_frame, video_frame) in enumerate(loader):
    ca_np = ca_frame[0].squeeze().numpy()
    vid_np = video_frame[0].squeeze().numpy()

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(ca_np, cmap='hot')
    plt.title("Calcium Frame")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(vid_np, cmap='gray')
    plt.title("Video Frame")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    if i >= 4:
        break  # just show first 5 pairs
