#!/bin/bash
#SBATCH --account=oz480
#SBATCH --job-name=roman_cls
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-7
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=/fred/oz480/aagrawal/roman/classifier/logs/roman_cls_%A_%a.out
#SBATCH --error=/fred/oz480/aagrawal/roman/classifier/logs/roman_cls_%A_%a.err
# Roman CLASSIFICATION of every cached object with the fold-0 fine-tuned model, 8 slices.
# COPY of finetune_roman.sbatch, changed: names, --array 0-7, --time 03:00:00, command. Writes only classify_roman_20261211/.

set -euo pipefail
module purge
module load cuda/12.0.0
module load gcc/13.2.0 python/3.11.5
source /fred/oz480/aagrawal/scope-env/bin/activate
export OMP_NUM_THREADS=8
export PYTHONPATH=/fred/oz480/aagrawal/umn/scope-ml
cd /fred/oz480/aagrawal/roman/classifier
nvidia-smi --query-gpu=name --format=csv,noheader
python -m src_roman_ft.classify_roman --model /fred/oz480/aagrawal/roman/classifier/runs/roman_ft_20261211/fold0/best.pt --cache /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211 \
    --out /fred/oz480/aagrawal/roman/classifier/classify_roman_20261211 --task $SLURM_ARRAY_TASK_ID --ntasks 8 --amp
