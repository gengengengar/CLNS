import cebra
from cebra import CEBRA
import numpy as np
from data_loader import load_video_data
import cebra.models
import matplotlib.pyplot as plt

#load ca imaging data
ca_imaging_data = cebra.load_data(file="/home/jkaatz/data/OF/ID631_20230729_OF.h5", key="mov")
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
print(cebra_model)

#train the model
cebra_model.fit(ca_imaging_data)

print("fit ran")

#plotting the results
embedding = cebra_model.transform(ca_imaging_data)
embedding.shape
cebra.plot_embedding(embedding)
plt.savefig("embedding_plot.png", dpi=300, bbox_inches='tight')
