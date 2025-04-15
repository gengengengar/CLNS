#!/bin/bash -l
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1 
#SBATCH --cpus-per-task=1
#SBATCH --partition=gpu
#SBATCH -G h100:2
#SBATCH --mem=24gb
#SBATCH --time=00:30:00 
#SBATCH --account=ag-nawrot
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.out
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.err


source /home/jkaatz/project/CLNS/.venv/bin/activate
export PYTHONPATH=/home/jkaatz/project/CLNS:$PYTHONPATH
python cebra_model.py