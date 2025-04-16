import os
import h5py
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
from tqdm import tqdm

from autoencoder import ConvAutoencoder  # assuming your model is in conv_autoencoder.py

# -----------------------------
# Custom Dataset Class
# -----------------------------
class VideoFrameDataset(Dataset):
    def __init__(self, h5_path, transform=None):
        self.transform = transform
        self.data = []

        with h5py.File(h5_path, 'r') as f:
            for behavior_key in f.keys():
                video = f[behavior_key][:]
                self.data.append(video)
        
        self.data = np.concatenate(self.data, axis=0)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        frame = self.data[idx]
        frame = frame.astype(np.float32) / 255.0  # normalize to [0, 1]
        frame = np.expand_dims(frame, axis=0)  # shape: (1, H, W)

        if self.transform:
            frame = self.transform(frame)

        return torch.tensor(frame, dtype=torch.float32)


# -----------------------------
# Training Loop
# -----------------------------
def train(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for batch in tqdm(dataloader, desc="Training"):
        batch = batch.to(device)
        recon, _ = model(batch)
        loss = criterion(recon, batch)
        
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
            recon, _ = model(batch)
            loss = criterion(recon, batch)
            running_loss += loss.item()
    return running_loss / len(dataloader)


# -----------------------------
# Main script
# -----------------------------
def main():
    # Parameters
    h5_file_path = "/home/jkaatz/project/CLNS/outputs/video_data/mouse_1.h5"  # adjust as needed
    batch_size = 32
    epochs = 10
    learning_rate = 1e-3
    latent_dim = 128
    val_split = 0.2
    model_save_path = "conv_autoencoder.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Dataset & Dataloaders
    dataset = VideoFrameDataset(h5_file_path)
    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Model, Loss, Optimizer
    model = ConvAutoencoder(latent_dim=latent_dim).to(device)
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
