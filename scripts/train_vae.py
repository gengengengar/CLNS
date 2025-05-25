import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# CLNS_DIR points to /home/jkaatz/project/CLNS
CLNS_DIR = PROJECT_ROOT / 'CLNS'
sys.path.insert(0, str(CLNS_DIR))

import h5py
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

from src.models.vae import ConvVAE
from src.data.loader import CaVideoPairedDataset

# -----------------------------
# VAE Loss Function
# -----------------------------
def vae_loss(recon_x, x, mu, logvar):
    # Reconstruction loss
    recon_loss = F.mse_loss(recon_x, x, reduction='mean')
    # KL Divergence loss
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss 

def log_weights(model, epoch):
    print(f"Epoch {epoch} - Weight Statistics:")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"   {name}: mean={param.data.mean().item():.6f}, std={param.data.std().item():.6f}")

# -----------------------------
# Training Loop
# -----------------------------
def train(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for ca_batch, video_batch in tqdm(dataloader, desc="Training"):
        ca_batch = ca_batch.to(device)
        video_batch = video_batch.to(device)
        recon, mu, logvar = model(video_batch)
        # print(f"we just recieved:")
        # print(f"x_recon.shape: {recon.shape}")
        # print(f"mu.shape: {mu.shape}")
        # print(f"logvar.shape: {logvar.shape}")
        loss = vae_loss(recon, video_batch, mu, logvar)  # compare the recon of ca_batch to video_batch
        
        optimizer.zero_grad()
        loss.backward()

        #log the gradient statistics
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                print(f"    {name} - grad mean: {param.grad.mean().item():.6f}, grad std: {param.grad.std().item():.6f}")

        optimizer.step()
        
        running_loss += loss.item()
    return running_loss / len(dataloader)


# -----------------------------
# Validation Loop
# -----------------------------
def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for ca_batch, video_batch in tqdm(dataloader, desc="Validation"):
            ca_batch = ca_batch.to(device)
            video_batch = video_batch.to(device)
            recon, mu, logvar = model(ca_batch)


            loss = vae_loss(recon, video_batch, mu, logvar)  # use custom loss function for VAE
            running_loss += loss.item()
    return running_loss / len(dataloader)


# -----------------------------
# Main script
# -----------------------------
def main():

    train_losses = []
    val_losses = []
    # Parameters
    h5_file_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.h5'
    video_path = PROJECT_ROOT / 'data/mouse_1/OF/ID631_20230729_OF.AVI'
    print(f"PROJECT_ROOT: {PROJECT_ROOT}")
    if h5_file_path.exists():
        print(f"File exists: {h5_file_path}")
    else:
        print(f"File does not exist: {h5_file_path}")
    batch_size = 32
    epochs = 40
    learning_rate = 1e-3
    latent_dim = 128
    val_split = 0.2
    model_save_path = PROJECT_ROOT / 'CLNS/outputs/model_states/conv_vae_mouse_1.pth'
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset & Dataloaders
    dataset = CaVideoPairedDataset(h5_file_path, video_path, time_steps=None, diffs=False)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    # for now, we will use the same dataset for training and validation
    # also, val and train gets shuffled randomly
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, drop_last=True, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, drop_last=True, shuffle=False, num_workers=4)

    # Model, Loss, Optimizer
    model = ConvVAE(latent_dim=latent_dim).to(device)
    criterion = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    # Training loop
    for epoch in range(1, epochs + 1):
        print(f"Epoch {epoch}/{epochs}")
        train_loss = train(model, train_loader, criterion, optimizer, device)
        val_loss = validate(model, val_loader, criterion, device)
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        #log the weights of the epoch
        log_weights(model, epoch)

        #add the losses to the lists
        train_losses.append(train_loss)
        val_losses.append(val_loss)

    # Save the model
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")
    # Save the losses
    loss_save_path = PROJECT_ROOT / 'CLNS/outputs/model_states/losses_mouse_1.npz'
    np.savez(loss_save_path, train_losses=train_losses, val_losses=val_losses)
    print(f"Losses saved to {loss_save_path}")

if __name__ == "__main__":
    main()
