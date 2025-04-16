#!/bin/bash
#SBATCH --job-name=cebra_embedding_animation
#SBATCH --output=embedding_animation_output.log
#SBATCH --error=embedding_animation_error.log
#SBATCH --partition=smp 
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -A ag-nawrot

# Activate virtual environment
source /home/jkaatz/project/CLNS/.venv/bin/activate  

# Run script
python embedding_animation.py