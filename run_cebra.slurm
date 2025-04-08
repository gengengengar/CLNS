#!/bin/bash
#SBATCH --job-name=cebra_gpu
#SBATCH --output=cebra_output.log
#SBATCH --error=cebra_error.log
#SBATCH --partition=gpu  
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH -A ag-nawrot

# Activate your virtual environment
source /home/jkaatz/project/CLNS/.venv/bin/activate  # adjust this path!

# Run your script
python cebra_model.py
