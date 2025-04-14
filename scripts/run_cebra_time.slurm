#!/bin/bash -l
#SBATCH --cpus-per-task=4 
#SBATCH --mem=8GB
#SBATCH --time=01:00:00 
#SBATCH --account=ag-nawrot
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/


source home/jkaatz/.venv/bin/activate
export PYTHONPATH=/home/jkaatz/project/CLNS:$PYTHONPATH
python cebra_model.py