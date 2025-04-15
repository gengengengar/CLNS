#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 
#SBATCH --cpus-per-task=4  # increase performance for large video files
#SBATCH --mem=64gb 
#SBATCH --time=00:30:00 
#SBATCH --account=ag-nawrot
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.out
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.err

source /home/jkaatz/project/CLNS/.venv/bin/activate
export PYTHONPATH=/home/jkaatz/project/CLNS:$PYTHONPATH
python load_video_data.py
