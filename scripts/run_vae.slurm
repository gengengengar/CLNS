#!/bin/bash
#SBATCH --job-name=vae_gpu_mouse_1
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.out
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH -A ag-nawrot

source /home/jkaatz/project/CLNS/.venv/bin/activate
export PYTHONPATH=/home/jkaatz/project/CLNS/src:$PYTHONPATH
python train_vae.py


