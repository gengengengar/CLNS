import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# CLNS_DIR points to /home/jkaatz/project/CLNS
CLNS_DIR = PROJECT_ROOT / 'CLNS'
sys.path.insert(0, str(CLNS_DIR))

import torch
import matplotlib.pyplot as plt
import numpy as np
from sklearn.manifold import TSNE
from sklearn.cluster import DBSCAN
from src.models.vae import ConvVAE
from src.data.loader import CaVideoPairedDataset
from src.data.tools import normalize

from PIL import Image
import imageio

# -----------------------------
# Load the trained model
# -----------------------------
def load_model(model_path, latent_dim=512, device=None):
    model = ConvVAE(latent_dim=latent_dim)
    
    # Use map_location to load the model onto CPU if there's no GPU
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)  # Ensure the model is on the right device
    model.eval()


    return model

def count_parameters(model):
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total number of trainable parameters: {total:,}")
    return total

# -----------------------------
# Plot Embedding Space using t-SNE
# -----------------------------
def plot_embedding_space(model, dataloader, device, output_dir, n_samples=500):
    # Extract latents from the model
    latents = []
    predictions = []
    labels = []
    video_frames = []
    total_samples = 0
    with torch.no_grad():
        for ca_batch, video_batch in dataloader:
            if total_samples >= n_samples: break
            ca_batch = ca_batch.to(device)
            # Get the latent space (mu)
            recon, mu, _ = model(ca_batch)

            encoder_output = model.encoder(ca_batch)
            print(f"Encoder output shape: {encoder_output.shape}")
            print(f"Encoder output min/max: {encoder_output.min().item()}, {encoder_output.max().item()}")
            print(f"Encoder output mean: {encoder_output.mean().item()}")

            latents.append(mu.cpu().numpy())
            predictions.append(recon.cpu().numpy())
            video_frames.append(video_batch.cpu().numpy())
            labels.append(video_batch.cpu().numpy())
            total_samples += ca_batch.size(0)  # Increment by the number of samples in the batch
            print(f"predictions shape: {np.array(predictions).shape}")
            print(f"video_frames shape: {np.array(video_frames).shape}")

    # Concatenate latents
    latents = np.concatenate(latents, axis=0)[:n_samples]
    video_frames = np.concatenate(video_frames, axis=0)[:n_samples]
    predictions = np.concatenate(predictions, axis=0)[:n_samples]
    print(f"Latents shape: {latents.shape}")
    # Debugging: Check for unique rows in latents
    unique_latents = np.unique(latents, axis=0)
    print(f"Number of unique latents: {unique_latents.shape[0]} out of {latents.shape[0]}")
    print(f"Latents min/max: {latents.min()}, {latents.max()}")


    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name} - mean: {param.data.mean().item()}, std: {param.data.std().item()}")
            break
    print(f"ca_batch shape: {ca_batch.shape}")
    print(f"ca_batch min/max: {ca_batch.min().item()}, {ca_batch.max().item()}")
    print(f"ca_batch mean: {ca_batch.mean().item()}")



    # Reduce to 2D using t-SNE
    tsne = TSNE(n_components=2, n_iter=300, perplexity=50, learning_rate=100, random_state=42)
    embeddings_2d = tsne.fit_transform(latents)
    print(f"t-SNE embeddings shape: {embeddings_2d.shape}")


    #normalizing the tsne 
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    embeddings_norm = scaler.fit_transform(embeddings_2d)

   

    gif_frames = []
    for i in range(n_samples):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        # Plot t-SNE with current point highlighted
        axes[0].scatter(embeddings_norm[:, 0], embeddings_norm[:, 1], c='lightgray', alpha=0.5)
        axes[0].scatter(embeddings_norm[i, 0], embeddings_norm[i, 1], c='red', s=50)
        axes[0].set_title("t-SNE Embedding")
        axes[0].axis('off')

        # Plot corresponding frame
        frame = video_frames[i].squeeze()  # Assuming shape is (1, H, W)
        frame_img = (frame * 255).astype(np.uint8)
        axes[1].imshow(frame_img, cmap='gray')
        axes[1].set_title("True Frame")
        axes[1].axis('off')

        #predicted frame
        pred_frame = predictions[i].squeeze()
        pred_img = (pred_frame * 255).astype(np.uint8)
        axes[2].imshow(pred_img, cmap='gray')
        axes[2].set_title("Predicted Frame")
        axes[2].axis('off')

        # Save the frame to memory
        fig.canvas.draw()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype='uint8')
        img = img.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        gif_frames.append(Image.fromarray(img))
        plt.close(fig)

    # Save GIF
    gif_path = os.path.join(output_dir, 'embedding_frame_alignment.gif')
    gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=100, loop=0)
    print(f"Saved animation GIF at {gif_path}")

    # Debugging: Check for unique rows in embeddings_2d
    # unique_embeddings = np.unique(embeddings_2d, axis=0)
    # print(f"t-SNE embeddings shape: {embeddings_2d.shape}")
    # print(f"Number of unique points in t-SNE embeddings: {unique_embeddings.shape[0]}")


    # Plot
    plt.figure(figsize=(8, 6))
    plt.scatter(embeddings_2d[:, 0], embeddings_2d[:, 1], c='blue', alpha=0.5)
    plt.title('Latent Space Embedding (t-SNE)')
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.savefig(os.path.join(output_dir, 'embedding_space_tsne.png'))
    plt.close()

    print(f"Saved t-SNE embedding space plot at {output_dir}/embedding_space_tsne.png")

    np.savez(
        os.path.join(output_dir, "embedding_data.npz"),
        tsne=embeddings_2d,
        frames=video_frames,
        predictions = predictions
        #cluster_labels=labels
    )
    print(f"saved the embedding and the frames to npz file at {output_dir}/embedding_data.npz")
    
# -----------------------------
# Plot Predicted vs Real Frames
# -----------------------------
def plot_predicted_vs_real(model, dataloader, device, output_dir, n_samples=5):
    print(f"recieved n_samples: {n_samples}")
    # Get a batch from the dataloader
    batch = next(iter(dataloader))
    ca_batch, video_batch = batch
    ca_batch = ca_batch.to(device)
    video_batch = video_batch.to(device)
    
    # Get model predictions
    with torch.no_grad():
        recon, _, _ = model(video_batch)
    recon_pixel_variance = recon.var(dim=0) # look at the variance across batches
    batch_pixel_variance = video_batch.var(dim=0)
    
    mean_recon_pixel_variance = recon_pixel_variance.mean().item()
    mean_batch_pixel_variance = batch_pixel_variance.mean().item()
    print(f"mean pixel-wise variance across the recon tensor: {mean_recon_pixel_variance}")
    print(f"mean pixel-wise variance across the batch tensor: {mean_batch_pixel_variance}")

    # Plot the first n_samples predicted vs real frames
    for i in range(min(n_samples, video_batch.size(0))):
        true_frame = video_batch[i].cpu().numpy().squeeze()
        pred_frame = recon[i].cpu().numpy().squeeze()

        print(f"[DEBUG] true_frame min/max: {true_frame.min()}/{true_frame.max()}")
        print(f"[DEBUG] pred_frame min/max: {pred_frame.min()}/{pred_frame.max()}")

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(true_frame, cmap='gray')
        axes[0].set_title(f"True Frame {i+1}")
        axes[0].axis('off')

        axes[1].imshow(pred_frame, cmap='gray')
        axes[1].set_title(f"Predicted Frame {i+1}")
        axes[1].axis('off')

        plt.savefig(os.path.join(output_dir, f'frame_{i+1}_true_vs_pred.png'))
        plt.close()

    print(f"Saved predicted vs real frame images to {output_dir}")

# -----------------------------
# Main function for running the visualization
# -----------------------------
def main():
    # Paths
    model_path = PROJECT_ROOT / 'CLNS/archive/ca_fr/lr1e-04_ep100_ld512/model.pth'
    h5_file_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.h5'
    video_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.AVI'
    output_dir = model_path.parent

    # Load dataset
    dataset = CaVideoPairedDataset(h5_file_path, video_path, time_steps=None, diffs=False)
    test_loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True, num_workers=4)
    test_loader_unshuffled = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    # Device setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = load_model(model_path, device=device)
    count_parameters(model)

    # Plot Embedding Space (t-SNE)
    plot_embedding_space(model, test_loader_unshuffled, device, output_dir, n_samples=3000)

    # Plot Predicted vs Real Frames
    plot_predicted_vs_real(model, test_loader, device, output_dir, n_samples=10)

if __name__ == "__main__":
    main()
