import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Define the project root (2 levels up from this script)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Recursively find all losses.npz files
loss_files = list(PROJECT_ROOT.glob('CLNS/outputs/model_states/**/losses.npz'))

print(f"Found {len(loss_files)} losses.npz files.")

for loss_file in loss_files:
    try:
        # Load loss data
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
        plt.title('Learning Curve')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()

        # Save the figure in the same directory
        save_dir = loss_file.parent
        save_path = save_dir / 'loss_curve.png'
        plt.savefig(save_path)
        plt.close()

        print(f"Saved loss curve to: {save_path}")

    except Exception as e:
        print(f"Failed to process {loss_file}: {e}")
