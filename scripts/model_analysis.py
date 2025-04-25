import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))  # Add the project root to the system path

import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from outputs.model_states import ConvVAE  # replace with actual path
from src.models import get_val_loader  # or however you load data

# Load model
model = ConvVAE()
model_path = PROJECT_ROOT / 'outputs/model_states/conv_vae_mouse_1.pth'
model.load_state_dict(torch.load(model_path))
model.eval()

# Collect latent vectors
latents = []
with torch.no_grad():
    for ca_batch, _ in get_val_loader():  # ignore video if not needed
        mu, logvar = model.encoder_fc(model.encoder(ca_batch)).chunk(2, dim=1)
        z = model.reparametrization(mu, logvar)
        latents.append(z)

latents = torch.cat(latents, dim=0).numpy()

# Use t-SNE for visualization
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
z_tsne = tsne.fit_transform(latents)

plt.figure(figsize=(8, 6))
plt.scatter(z_tsne[:, 0], z_tsne[:, 1], alpha=0.7)
plt.title("Latent Space Visualization (t-SNE)")
plt.xlabel("Component 1")
plt.ylabel("Component 2")
plt.grid(True)
plt.show()
