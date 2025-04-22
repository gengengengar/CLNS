import os
import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))  # Add the project root to the system path

from dotenv import load_dotenv
import h5py         #handle .h5 files
import numpy as np  #data transformation
import pickle       #save and load data
import matplotlib.pyplot as plt 
from matplotlib.animation import PillowWriter
from src.data.loader import load_h5_data


if __name__ == "__main__":
    test_h5_file = '../CeA_exploratory/ID631_20230729_OF/ID631_20230729_OF.h5'
    data = load_h5_data(test_h5_file)

    #handle output directory with pathlib
    load_dotenv()
    output_dir = PROJECT_ROOT / os.getenv("PLOTS_DIR")
    # Create the output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)


    #print the keys and shapes of the data
    for key, value in data.items():
        print(f"Key: {key} | Shape: {value.shape}")
        if key == 'mov':
            print(f"Sample from 'mov': {value[0]}")
    print(f"Number of keys: {len(data.keys())}")


    print("Data loaded successfully!")
    print("define the frame to be plotted")
    #plot a 128x128 frame from the 'mov' key
    mov_data = data['mov']
    #define the 128x128 frame
    start_row, start_col = 15, 45
    end_row, end_col = start_row + 150, start_col + 150
    #extract the frame for number of timesteps
    time_steps = 500
    window_data = mov_data[:time_steps, start_row:end_row, start_col:end_col]


    print("making the JIF :s")
    #create a gif of the window data
    output_dir = 'outputs/plots'
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    #name the filename based on the number of timesteps
    gif_filename = f"{output_dir}/mov_window_{time_steps}_steps.gif"

    #make the JIF :D
    fig, ax = plt.subplots(figsize=(6, 6))
    
    writer = PillowWriter(fps=20)  # Create the PillowWriter object
    writer.setup(fig, gif_filename, dpi=100)  # Setup the writer with the figure and filename

    for t in range(time_steps):
        ax.clear()
        ax.imshow(window_data[t], cmap="hot", aspect="auto")
        ax.set_title(f"Time Step: {t}")
        ax.axis("off")
        fig.canvas.draw()
        writer.grab_frame()  # Grab the current frame

    writer.finish()  # Finalize the writer
    plt.close(fig)

