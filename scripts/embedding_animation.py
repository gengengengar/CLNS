import numpy as np
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import h5py
from src.data.loader import load_h5_data
import os
from src.data.loader import load_video_data


# get the video data from the hdf5 file
# or create the hdf5 file if path is empty
video_h5_file = "outputs/video_data/video_data.h5"
if not os.path.exists(video_h5_file): 
    print("Video HDF5 file not found. Generating it...")
    load_video_data(video_dir="/home/jkaatz/data/OF", max_frames=None, output_h5_file=video_h5_file)

# --- Load Video Data from HDF5 ---
print("loading the video data from the HDF5 file")
video_h5_file = "outputs/video_data/video_data.h5"
video_data = load_h5_data(video_h5_file)["video"]  # shape: (num_frames, height, width)

# Load the saved 2D embedding
print("loading tsne 2d embedding outputs")
embedding_2d = np.load("outputs/embedding_outputs/embedding_2d_tsne.npy")




# Ensure video and embedding lengths match
num_frames = min(len(video_data), len(embedding_2d))
embedding_2d = embedding_2d[:num_frames]
video_data = video_data[:num_frames]
print("files snipped to same length")
# --- Setup the Figure ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# Plot placeholders
scatter = ax1.scatter([], [], c=[], cmap='viridis', s=10)
ax1.set_xlim(embedding_2d[:, 0].min(), embedding_2d[:, 0].max())
ax1.set_ylim(embedding_2d[:, 1].min(), embedding_2d[:, 1].max())
ax1.set_title("t-SNE Embedding")

frame_image = ax2.imshow(np.zeros_like(video_data[0]), cmap='gray', vmin=0, vmax=255)
ax2.axis('off')
ax2.set_title("Video Frame")

# --- Animation Update Function ---
def update(frame):
    scatter.set_offsets(embedding_2d[:frame + 1])
    scatter.set_array(np.linspace(0, 1, frame + 1))  # optional gradient color
    frame_image.set_data(video_data[frame])
    return scatter, frame_image


print("create animation object ani")
# --- Create the Animation ---
ani = animation.FuncAnimation(
    fig, update, frames=num_frames, interval=40, blit=False
)

# --- Save or Show ---
ani.save("outputs/plots/embedding_video_side_by_side.gif", writer="Pillow", dpi=300)

# plt.show()  # uncomment to display interactively
print("object should have been written")