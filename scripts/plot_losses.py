import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Define the project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
loss_file = PROJECT_ROOT / 'CLNS/outputs/model_states/lr1e-04_ep100_ld256/losses.npz'

# Load the loss data
loss_data = np.load(loss_file)
train_losses = loss_data['train_losses']
val_losses = loss_data['val_losses']

# Plotting
epochs = range(1, len(train_losses) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_losses, label='Training Loss', marker='o')
plt.plot(epochs, val_losses, label='Validation Loss', marker='s')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Learning Curve: calcium frame -> video frame prediction')
plt.legend()
plt.grid(True)
plt.tight_layout()

# Save the figure
save_dir = loss_file.parent
save_dir.mkdir(parents=True, exist_ok=True)  # make sure directory exists
save_path = save_dir / 'loss_curve_mouse_1.png'

plt.savefig(save_path)

print(f"Loss curve saved to {save_path}")
