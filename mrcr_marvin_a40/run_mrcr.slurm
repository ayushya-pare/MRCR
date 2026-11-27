#!/bin/bash
#SBATCH --job-name=mrcr-a40
#SBATCH --partition=mlgpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a40:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=mrcr-%j.out
#SBATCH --error=mrcr-%j.err

# Check partition, GPU resource syntax, and time limit on Marvin.
# If required, add: #SBATCH --account=YOUR_ACCOUNT

# Stop the job on errors.
set -e

# Start from the folder where you submitted sbatch.
cd "$SLURM_SUBMIT_DIR"

# Use the helper script in the same folder.
bash run_mrcr.sh
