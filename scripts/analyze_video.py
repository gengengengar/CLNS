import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# CLNS_DIR points to /home/jkaatz/project/CLNS
CLNS_DIR = PROJECT_ROOT / 'CLNS'
sys.path.insert(0, str(CLNS_DIR))
import numpy as np
from PIL import Image, ImageDraw
import imageio
from src.data.loader import CaVideoPairedDataset

# Parameters
h5_file_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.h5'
video_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.AVI'
output_gif_path = PROJECT_ROOT / 'CLNS/outputs/plots/data_vis.gif'
time_steps = 50  # Number of time steps to visualize

# Load the dataset
dataset = CaVideoPairedDataset(h5_file_path, video_path, time_steps=time_steps, diffs=False)

# Create a list to store frames for the GIF
frames = []

# Loop through the dataset for the specified number of time steps
for i in range(time_steps):
    ca_frame, video_frame = dataset[i]

    # Convert tensors to NumPy arrays and scale to [0, 255] for visualization
    ca_frame = (ca_frame.numpy().squeeze() * 255).astype(np.uint8)  # Shape: (H, W)
    video_frame = (video_frame.numpy().squeeze() * 255).astype(np.uint8)  # Shape: (H, W)

    # Convert frames to PIL images
    ca_image = Image.fromarray(ca_frame).convert("L")  # Grayscale
    video_image = Image.fromarray(video_frame).convert("L")  # Grayscale

    # Create a blank canvas to combine the two images side by side
    combined_width = ca_image.width + video_image.width
    combined_height = max(ca_image.height, video_image.height)
    combined_image = Image.new("L", (combined_width, combined_height))

    # Paste the calcium and video frames side by side
    combined_image.paste(ca_image, (0, 0))
    combined_image.paste(video_image, (ca_image.width, 0))

    # Add the combined image to the frames list
    frames.append(combined_image)

# Save the frames as a GIF
frames[0].save(
    output_gif_path,
    save_all=True,
    append_images=frames[1:],
    duration=100,  # Duration per frame in milliseconds
    loop=0  # Infinite loop
)

print(f"GIF saved to {output_gif_path}")