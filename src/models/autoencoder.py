import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvAutoencoder(nn.Module):
    def __init__(self, latent_dim=128):
        super(ConvAutoencoder, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),  # 128x128
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), # 64x64
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),# 32x32
            nn.ReLU(),
            nn.Flatten(),   # turn 32x32 filters into 1D vector
            nn.Linear(128 * 32 * 32, latent_dim) # link 
        )
        
        # Decoder
        self.decoder_fc = nn.Linear(latent_dim, 128 * 32 * 32)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), # 64x64
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 128x128
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),   # 256x256
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        x_recon = self.decoder_fc(z)
        x_recon = x_recon.view(-1, 128, 32, 32)
        x_recon = self.decoder(x_recon)
        return x_recon, z
