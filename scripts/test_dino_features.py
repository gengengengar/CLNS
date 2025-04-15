import h5py
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

def visualize_features_tsne(feature_h5_file, perplexity=30, random_state=42):
    """Load DINO-extracted features and visualize them in 2D using t-SNE."""
    
    # Load the extracted features from the HDF5 file
    with h5py.File(feature_h5_file, 'r') as f:
        features = f['features'][:]  # Load feature data
    
    print(f"Loaded features with shape: {features.shape}")

    # Flatten the feature tensors (if necessary)
    if len(features.shape) > 2:  
        features = features.reshape(features.shape[0], -1)  # Flatten each feature vector

    print(f"Flattened features shape: {features.shape}")

    # Apply t-SNE for dimensionality reduction
    tsne = TSNE(n_components=2, perplexity=perplexity, random_state=random_state)
    features_2d = tsne.fit_transform(features)

    # Plot the t-SNE result
    plt.figure(figsize=(10, 6))
    plt.scatter(features_2d[:, 0], features_2d[:, 1], alpha=0.7, cmap='viridis')
    plt.title("t-SNE Visualization of DINO Features")
    plt.xlabel("t-SNE Component 1")
    plt.ylabel("t-SNE Component 2")
    plt.colorbar(label="Feature Density")
    plt.show()

# Example usage
feature_h5 = './test/video_features.h5'
visualize_features_tsne(feature_h5)
