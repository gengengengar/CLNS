#!/bin/bash -l
#SBATCH --cpus-per-task=4 
#SBATCH --mem=8GB
#SBATCH --time=01:00:00 
#SBATCH --account=ag-nawrot
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.out
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.err


source /home/jkaatz/project/CLNS/.venv/bin/activate
export PYTHONPATH=/home/jkaatz/project/CLNS:$PYTHONPATH
python analyze_video.py