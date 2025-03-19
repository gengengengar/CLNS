import os
import h5py         #handle .h5 files
import numpy as np  #data transformation
import pickle       #save and load data
import matplotlib.pyplot as plt 

def load_h5_data(h5_file):

    """
    Load data from h5 file
    
    Return: List of data
    """

    data = {}
    with h5py.File(h5_file, 'r') as f:
        for key in f.keys():
            data[key] = np.array(f[key])
    return data

if __name__ == "__main__":
    test_h5_file = './test/ID631_20230729_OF.h5'
    data = load_h5_data(test_h5_file)


    #save the movie key data to a pickle file
    key_to_save = 'movie'
    if key_to_save in data:
        key_data = data[key_to_save]
        with open(f'{key_to_save}.pkl', 'wb') as f:
            pickle.dump(key_data, f)
        print(f"Data for key '{key_to_save}' saved to {key_to_save}.pkl")
    else:
        print(f"Key '{key_to_save}' not found in the data")

    #print the keys and shapes of the data
    for key, value in data.items():
        print(f"Key: {key} | Shape: {value.shape}")
        if key == 'mov':
            print(f"Sample from 'mov': {value[0]}")
    print(f"Number of keys: {len(data.keys())}")

    #plot the time evolution of a single pixel
    # Define the dimensions of the grid
    rows, cols = data['mov'].shape[1:3]  # Get the spatial dimensions (200, 257)
    grid_size = 3  # Define a 3x3 grid
    time_range = slice(1000, 2000) #select the first 1000 frames
    
    # Generate equally distributed row and column indices for the grid
    row_indices = np.linspace(0, rows - 1, grid_size, dtype=int)
    col_indices = np.linspace(0, cols - 1, grid_size, dtype=int)

#    Plot the time evolution for each pixel in the grid
    plt.figure(figsize=(12, 8))
    for i, row in enumerate(row_indices):
        for j, col in enumerate(col_indices):
            #Extract the time evolution for the current pixel
            pixel_time_series = data['mov'][time_range, row, col]
        
            # Plot the time series
            plt.plot(range(1000), pixel_time_series, label=f"Pixel ({row}, {col})")
    
    # Add plot details
    plt.title("Time Evolution of Pixels from a 3x3 Grid")
    plt.xlabel("Time Points")
    plt.ylabel("Fluorescence Intensity")
    plt.legend()
    plt.grid()
    plt.show()

