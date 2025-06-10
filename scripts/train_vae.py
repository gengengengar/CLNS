#allow for dynamic naming and directory access
import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
# CLNS_DIR points to /home/jkaatz/project/CLNS
CLNS_DIR = PROJECT_ROOT / 'CLNS'
sys.path.insert(0, str(CLNS_DIR))

#all imports regarding training and processing
import h5py
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm
import imageio
from src.models.vae import ConvVAE
from src.data.loader import CaVideoPairedDataset

import argparse #for multi config training runs

# -----------------------------
# VAE Loss Function
# -----------------------------
def vae_loss(recon_x, x, mu, logvar):
    # Reconstruction loss
    recon_loss = F.mse_loss(recon_x, x, reduction='sum') / x.size(0)
    # KL Divergence loss
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon_loss + kl_loss 

# -----------------------------
# Training Loop
# -----------------------------
def train(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0

    for ca_batch, video_batch in tqdm(dataloader, desc=f"Training"):
        ca_batch = ca_batch.to(device)
        video_batch = video_batch.to(device)
        recon, mu, logvar = model(ca_batch)

        loss = vae_loss(recon, video_batch, mu, logvar)

        optimizer.zero_grad()
        loss.backward()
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

def train_one_run(learning_rate, latent_dim):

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
    epochs = 50
    #learning_rate = 1e-3
    #latent_dim = 512
    
    val_split = 0.2 

    
    #create a run name
    run_name = f"lr{learning_rate:.0e}_ep{epochs}_ld{latent_dim}"
    #handle directory for the current run
    run_output_dir = PROJECT_ROOT / f'CLNS/outputs/model_states/{run_name}'
    #final paths for the run for losses and model
    model_save_path = run_output_dir / 'model.pth'
    loss_save_path = run_output_dir / 'losses.npz'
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

    train_loader = DataLoader(train_dataset, batch_size=batch_size, drop_last=True, shuffle=True, num_workers=1)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, drop_last=True, shuffle=False, num_workers=1)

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


        #add the losses to the lists
        train_losses.append(train_loss)
        val_losses.append(val_loss)

    # Save the model
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")
    # Save the losses
    np.savez(loss_save_path, train_losses=train_losses, val_losses=val_losses)
    print(f"Losses saved to {loss_save_path}")



# -----------------------------
# Main script
# -----------------------------
def main():
    learning_rates = [2e-4, 4e-4, 6e-4, 8e-4]
    latent_dims = [128, 256, 512]

    for lr in learning_rates:
        for ld in latent_dims:
            print(f"\nStarting training run with lr={lr}, latent_dim={ld}")
            train_one_run(learning_rate=lr, latent_dim=ld)

if __name__ == "__main__":
    main()
