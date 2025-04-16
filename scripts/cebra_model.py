import cebra
from cebra import CEBRA
import numpy as np
<<<<<<< HEAD
from src.data.loader import load_video_data
=======
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b
import cebra.models
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

<<<<<<< HEAD
#load ca imaging data
ca_imaging_data = cebra.load_data(file="/home/jkaatz/data/OF/ID631_20230729_OF.h5", key="mov")
=======

#from src.data.loader import load_video_data


#load ca imaging data
print("loading ca imaging data")
ca_imaging_data = cebra.load_data(file="/home/jkaatz/data/OF/ID631_20230729_OF.h5", key="mov")
print("completed!")
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b
#reshape to 2D array
ca_imaging_data = ca_imaging_data.reshape(ca_imaging_data.shape[0], -1)  # Reshape to (:, 250000)
ca_imaging_data.shape  # (1000, 250000)

#load behavior data
#from data_loader import load_video_data
#path to the video
#test_video_dir = './test'
#frame_rate = load_video_data(test_video_dir, max_frames=500)
#print(frame_rate)

#now load the video data with the cebra loader
#video_data = cebra.load_data(file="./test/video_data.h5")

<<<<<<< HEAD

=======
print("initializing CEBRA model")
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b
#initialize the cebra model
cebra_model = CEBRA(
    #model_architecture = "offset10-model",
    device = 'cuda',
    criterion = 'infonce',
    conditional = 'time',
    batch_size = None,  # None for full batch
    learning_rate = 0.001,
    max_iterations = 10,
    time_offsets = 10,
    output_dimension = 8,
    verbose = True
)
<<<<<<< HEAD
=======
print("complete!")
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b
print(cebra_model)

#train the model
cebra_model.fit(ca_imaging_data)

print("fit ran")

#plotting the results
embedding = cebra_model.transform(ca_imaging_data)
embedding.shape
cebra.plot_embedding(embedding)
<<<<<<< HEAD
plt.savefig("outputs/plots/embedding_plot.png", dpi=300, bbox_inches='tight')
=======
plt.savefig("/home/jkaatz/project/CLNS/outputs/plots/embedding_plot.png", dpi=300, bbox_inches='tight')
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b




# Reduce to 2D
embedding_2d = TSNE(n_components=2, random_state=42).fit_transform(embedding)
#save it 
<<<<<<< HEAD
np.save("outputs/embeddings/embedding_2d_tsne.npy", embedding_2d)
=======
np.save("/home/jkaatz/project/CLNS/outputs/embeddings/embedding_2d_tsne.npy", embedding_2d)
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b


# Plot the reduced embedding for visualization
plt.figure(figsize=(8, 6))
plt.scatter(embedding_2d[:, 0], embedding_2d[:, 1], c=np.arange(embedding_2d.shape[0]), cmap='viridis', s=5, alpha=0.8)
plt.colorbar(label='Time')
plt.title("2D Embedding after t-SNE")
plt.xlabel("t-SNE Dim 1")
plt.ylabel("t-SNE Dim 2")
plt.tight_layout()
<<<<<<< HEAD
plt.savefig("./outputs/plots/embedding_2d_tsne.png", dpi=300)
plt.show()
=======
plt.savefig("/home/jkaatz/project/CLNS/outputs/plots/embedding_2d_tsne.png", dpi=300)
plt.show()
>>>>>>> 60bc3b0822deebcc2810967f6ac9d527c32c2a3b
