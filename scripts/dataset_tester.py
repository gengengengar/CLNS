import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))  # Add the project root to the system path
print(f"Project root: {PROJECT_ROOT}")
from CLNS.src.data.loader import CaVideoPairedDataset  # import the dataset class


# Paths to  files using absolute paths
ca_h5_path = PROJECT_ROOT / 'ID631_20230729_OF/ID631_20230729_OF.h5'
video_path = PROJECT_ROOT / 'ID631_20230729_OF/ID631_20230729_OF.AVI'

# Create the dataset with a small frame cap
dataset = CaVideoPairedDataset(
    ca_h5_path=ca_h5_path,
    video_path=video_path,
    time_steps=10  # Limit to 10 frames for quick testing
)

# Print length
print(f"Dataset length: {len(dataset)}")

# Load and inspect a few items
for i in range(len(dataset)):
    ca_tensor, video_tensor = dataset[i]
    print(f"Sample {i}:")
    print(f"  Calcium tensor shape: {ca_tensor.shape}, dtype: {ca_tensor.dtype}, min/max: {ca_tensor.min().item()}/{ca_tensor.max().item()}")
    print(f"  Video tensor shape: {video_tensor.shape}, dtype: {video_tensor.dtype}, min/max: {video_tensor.min().item()}/{video_tensor.max().item()}")