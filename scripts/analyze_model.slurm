#!/bin/bash
#SBATCH --job-name=analyze_model_vae
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.out
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH -A ag-nawrot

# Activate virtual environment
source /home/jkaatz/project/CLNS/.venv/bin/activate  

# Run script
python analyze_model.py