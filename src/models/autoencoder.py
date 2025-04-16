import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvVAE(nn.Module):
    def __init__(self, latent_dim=128):
        super(ConvVAE, self).__init__()
        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 4, stride=2, padding=1),  # 128x128
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2, padding=1), # 64x64
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),# 32x32
            nn.ReLU(),
            nn.Flatten(),   # turn 32x32 filters into 1D vector
        )
        self.encoder_fc = nn.Linear(128 * 32 * 32, 2 * latent_dim)
        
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

    def reparametrization(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.encoder_fc(h).chunk(2, dim=1) #split the hidden into the mu and logvar 
        z = self.reparametrization(mu, logvar)
        x_recon = self.decoder_fc(z).view(-1, 128, 32, 32)
        x_recon = self.decoder(x_recon)
        return x_recon, mu, logvar
