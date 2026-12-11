#!/bin/bash
#SBATCH --account=oz480
#SBATCH --job-name=roman_pre_smoke
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=/fred/oz480/aagrawal/roman/classifier/logs/roman_pre_smoke_%A_%a.out
#SBATCH --error=/fred/oz480/aagrawal/roman/classifier/logs/roman_pre_smoke_%A_%a.err
# Roman PRETRAINING SMOKE TEST, after the cache: 1 A100, 20,000 objects, 1 epoch, to measure speed and
# memory before the full run. Settings = full100_mcas_fw_lr3.sbatch (the best DP2 model: MCA top 50, fixed-weight fold mixture,
# lr 3e-4) EXCEPT Roman: cache_roman_20261211, side 15, error channel off, block masking scaled to the span (code src_roman_pre).
# COPY of roman_full_mca.sbatch (milan-gpu, 1 A100, cuda 12.0), changed: names, no array, 8 CPUs, 96 GB, --time 02:00:00, command.
# Writes only runs/roman_pre_smoke_20261211/.

set -euo pipefail
module purge
module load cuda/12.0.0
module load gcc/13.2.0 python/3.11.5
source /fred/oz480/aagrawal/scope-env/bin/activate
export OMP_NUM_THREADS=8
export PYTHONPATH=/fred/oz480/aagrawal/umn/scope-ml
cd /fred/oz480/aagrawal/roman/classifier
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd /fred/oz480/aagrawal/roman/classifier/src_roman_pre
torchrun --standalone --nnodes=1 --nproc_per_node=1 train_pretrain.py --out /fred/oz480/aagrawal/roman/classifier/runs/roman_pre_smoke_20261211 --cache /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211 --encoder rope --d-model 128 --n-heads 8 --fold-layers 4 --cand-layers 2 --unf-layers 4 --n-harm 4 --batch 32 --lr 3e-4 --weight-decay 0.05 --warmup 1000 --val-frac 0.1 --seed 0 --fold-chunk 512 --amp --workers 6 --log-every 100 --mag-transform none --likelihood laplace --fvu-weight 1.0 --rank-weight 1.0 --rank-tau 0.1 --fvu-cap 5.0 --fvu-kind abs --side-dim 15 --normalize --ce-weight 1 --grad-checkpoint --mca-scores /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211/mca_scores.npz --mca-tau 1.0 --epochs 1 --limit 20000
