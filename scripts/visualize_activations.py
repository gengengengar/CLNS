import os
import sys
from pathlib import Path
import torch
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import DataLoader
from PIL import Image

# -----------------------------
# Project Imports
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLNS_DIR = PROJECT_ROOT / 'CLNS'
sys.path.insert(0, str(CLNS_DIR))

from src.models.vae import ConvVAE
from src.data.loader import CaVideoPairedDataset
    
    
# -----------------------------
# Load model
# -----------------------------
def load_model(model_path, latent_dim=512, device=None):
    model = ConvVAE(latent_dim=latent_dim)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def visualize_filter_activations_gif_multiframe(model, dataloader, device, output_dir, max_frames=32, layer_idx=0, max_filters=32):
    """
    Extract activations from a conv layer over multiple video frames (time dimension),
    then create GIFs showing filter activations evolving over time for the first few samples.
    """

    print(f"Generating activation map GIFs over time for conv layer {layer_idx} on up to {max_frames} frames.")

    os.makedirs(output_dir, exist_ok=True)

    activations = []

    def hook_fn(module, input, output):
        activations.append(output.detach().cpu())

    conv_layers = [layer for layer in model.encoder.children() if isinstance(layer, torch.nn.Conv2d)]
    if layer_idx >= len(conv_layers):
        raise IndexError(f"Layer index {layer_idx} is out of bounds. Model has {len(conv_layers)} Conv2d layers.")

    hook_handle = conv_layers[layer_idx].register_forward_hook(hook_fn)

    all_activations = []
    with torch.no_grad():
        for ca_batch, video_batch in dataloader:
            ca_batch = ca_batch.to(device)
            activations.clear()
            _ = model.encoder(ca_batch)
            # activations[0] shape: (batch_size, channels, H, W)
            all_activations.append(activations[0])
            if sum(a.shape[0] for a in all_activations) >= max_frames:
                break
    hook_handle.remove()

    # Concatenate batches to get time axis: (time, channels, H, W)
    all_activations = torch.cat(all_activations, dim=0)
    all_activations = all_activations[:max_frames]
    n_frames, n_filters, h, w = all_activations.shape

    print(f"Collected {n_frames} frames of activations with {n_filters} filters each.")

    # Limit number of filters to visualize
    n_filters = min(n_filters, max_filters)

    n_cols = 4
    n_rows = (n_filters + n_cols - 1) // n_cols

    # Normalize each filter across all frames
    # shape (n_frames, n_filters, h, w)
    min_per_filter = all_activations[:, :n_filters].amin(dim=(0,2,3), keepdim=True)
    max_per_filter = all_activations[:, :n_filters].amax(dim=(0,2,3), keepdim=True)

    norm_activations = (all_activations[:, :n_filters] - min_per_filter) / (max_per_filter - min_per_filter + 1e-8)
    norm_activations = (norm_activations * 255).byte().numpy()

    frames = []
    for t in range(n_frames):
        grid_img = np.zeros((w * n_rows, h * n_cols), dtype=np.uint8)
        for i in range(n_filters):
            row = i // n_cols
            col = i % n_cols
            grid_img[row*h:(row+1)*h, col*w:(col+1)*w] = norm_activations[t, i]
        pil_img = Image.fromarray(grid_img, mode='L')
        frames.append(pil_img)

    # Save GIF
    gif_path = os.path.join(output_dir, f"filter_activations_layer{layer_idx}_time{n_frames}frames.gif")
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=100, loop=0)
    print(f"Saved activation map GIF: {gif_path}")



# -----------------------------
# Main
# -----------------------------
def main():
    model_path = PROJECT_ROOT / 'CLNS/outputs/model_states/lr1e-04_ep50_ld512/model.pth'
    h5_file_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.h5'
    video_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.AVI'
    output_dir = model_path.parent
    os.makedirs(output_dir, exist_ok=True)

    dataset = CaVideoPairedDataset(h5_file_path, video_path, time_steps=None, diffs=False)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(model_path, device=device)

    # Visualize GIF of filter activations over time for conv layer 0
    visualize_filter_activations_gif_multiframe(
        model=model,
        dataloader=dataloader,
        device=device,
        output_dir=output_dir,
        max_frames=64,
        layer_idx=0,
        max_filters=16
    )


if __name__ == "__main__":
    main()