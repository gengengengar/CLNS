import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))  # Add the project root to the system path

import h5py
import torch
import torch.nn.functional as F
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

from src.models.vae import ConvVAE
from src.data.loader import VideoFrameDataset
from src.data.loader import CalciumImagingDataset

# -----------------------------
# VAE Loss Function
# -----------------------------
def vae_loss(recon_x, x, mu, logvar):
    # Reconstruction loss
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    # KL Divergence loss
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + kl_loss / x.size(0)  # average over batch size

# -----------------------------
# Training Loop
# -----------------------------
def train(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for batch in tqdm(dataloader, desc="Training"):
        batch = batch.to(device)
        recon, mu, logvar = model(batch)
        loss = vae_loss(recon, batch, mu, logvar)  # use custom loss function for VAE
        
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
        for batch in tqdm(dataloader, desc="Validation"):
            batch = batch.to(device)
            recon, mu, logvar = model(batch)
            loss = vae_loss(recon, batch, mu, logvar)  # use custom loss function for VAE
            running_loss += loss.item()
    return running_loss / len(dataloader)


# -----------------------------
# Main script
# -----------------------------
def main():
    # Parameters
    h5_file_path = PROJECT_ROOT / 'ID631_20230729_OF/ID631_20230729_OF.h5'
    batch_size = 32
    epochs = 10
    learning_rate = 1e-3
    latent_dim = 128
    val_split = 0.2
    model_save_path = PROJECT_ROOT / 'CLNS/outputs/model_states/conv_vae_mouse_1.pth'
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)


    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset & Dataloaders
    dataset = CalciumImagingDataset(h5_file_path)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    # for now, we will use the same dataset for training and validation
    # also, val and train gets shuffled randomly
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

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

    # Save the model
    torch.save(model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")


if __name__ == "__main__":
    main()
