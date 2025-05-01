#!/bin/bash
#SBATCH --job-name=create_diff_frames
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.out
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.err
#SBATCH --partition=smp 
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -A ag-nawrot

# Activate virtual environment
source /home/jkaatz/project/CLNS/.venv/bin/activate  

# Run script
python diff.py