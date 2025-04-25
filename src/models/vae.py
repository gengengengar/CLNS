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
        # dynamically compute the flatten size
        dummy_input = torch.zeros(1, 1, 128, 128)
        with torch.no_grad():
            dummy_out = self.encoder(dummy_input)
            self.flattened_size = dummy_out.view(1, -1).shape[1]
        self.encoder_fc = nn.Linear(self.flattened_size, latent_dim * 2)
        
    
        # Decoder
        self.decoder_fc = nn.Linear(latent_dim, self.flattened_size)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1), # 64x64
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),  # 128x128
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),   # keep 128x128
            nn.Sigmoid()
        )

    def reparametrization(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        h = self.encoder(x)
        print(f"Encoder output shape: {h.shape}")
        try:
            self.encoder_fc(h).chunk(2, dim=1)  # split the hidden into the mu and logvar
        except RuntimeError as e:
            print(f"Error during chunking: {e}")
            print(f"Hidden shape: {h.shape}")
            raise e
        mu, logvar = self.encoder_fc(h).chunk(2, dim=1) #split the hidden into the mu and logvar 
        z = self.reparametrization(mu, logvar)
        print(f"z.shape: {z.shape}")
        x_recon = self.decoder_fc(z)
        x_recon = x_recon.view(32, 128, 16, 16)
        x_recon = self.decoder(x_recon)
        
        print(f"we're about to pass:")
        print(f"x_recon.shape: {x_recon.shape}")
        print(f"mu.shape: {mu.shape}")
        print(f"logvar.shape: {logvar.shape}")
        return x_recon, mu, logvar
