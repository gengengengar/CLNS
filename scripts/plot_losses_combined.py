import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Define the project root (2 levels up from this script)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Recursively find all losses.npz files

loss_files = [
    f for f in PROJECT_ROOT.glob('CLNS/outputs/model_states/**/losses.npz')
    if "ep50" in f.parent.name
]


print(f"Found {len(loss_files)} losses.npz files.")

plt.figure(figsize=(12, 7))

Y_MIN = 0.0
Y_MAX = 200.0

for loss_file in loss_files:
    try:
        # Load loss data
        loss_data = np.load(loss_file)
        val_losses = loss_data['val_losses']
        epochs = range(1, len(val_losses) + 1)

        if np.any(val_losses > Y_MAX):  # conservative filter
            print(f"Skipping {loss_file} due to exploding losses.")
            continue

        # Use the parent directory name as label
        run_label = loss_file.parent.name

        # Plot validation loss
        plt.plot(epochs, val_losses, label=run_label)

    except Exception as e:
        print(f"Failed to process {loss_file}: {e}")

# Finalize plot
plt.xlabel('Epoch')
plt.ylabel('Validation Loss')
plt.title('Validation Loss Curves Across Runs')
plt.legend(fontsize='small', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True)
plt.tight_layout()

# Save the combined figure
combined_plot_path = PROJECT_ROOT / 'CLNS/outputs/model_states/combined_val_loss_curves.png'
plt.savefig(combined_plot_path, bbox_inches='tight')
plt.close()

print(f"Combined validation loss plot saved to {combined_plot_path}")
