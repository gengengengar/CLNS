#!/bin/bash

# Define your sweep values
learning_rates=(1e-3 1e-4 1e-5)
latent_dims=(128 256 512)

for lr in "${learning_rates[@]}"
do
  for ld in "${latent_dims[@]}"
  do
    job_name="vae_ld${ld}_lr${lr}"
    
    sbatch <<EOF
#!/bin/bash
#SBATCH --job-name=$job_name
#SBATCH --output=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.out
#SBATCH --error=/home/jkaatz/project/CLNS/outputs/logs/slurm-%j.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH -A ag-nawrot

source /home/jkaatz/project/CLNS/.venv/bin/activate
export PYTHONPATH=/home/jkaatz/project/CLNS/src:\$PYTHONPATH

python train_vae.py --lr $lr --latent_dim $ld
EOF
    echo "Submitted job for lr=$lr, latent_dim=$ld"
  done
done
