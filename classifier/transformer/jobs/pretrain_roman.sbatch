#!/bin/bash
#SBATCH --account=oz480
#SBATCH --job-name=roman_pre
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=4-00:00:00
#SBATCH --output=/fred/oz480/aagrawal/roman/classifier/logs/roman_pre_%A_%a.out
#SBATCH --error=/fred/oz480/aagrawal/roman/classifier/logs/roman_pre_%A_%a.err
# Roman PRETRAINING, full (from scratch on all Roman light curves). COPY of full100_mcas_fw_lr3.sbatch (the
# best DP2 model: 1 node x 4 A100, 32 CPUs, torchrun, same model and loss settings), changed: names, cache_roman_20261211 and its
# MCA score table, --side-dim 15, code src_roman_pre (8 filters, block masking scaled to the span, time range 0.002-60 d),
# --epochs 20 (1.8M objects = 5.5x DP2; check the smoke test's speed first), --mem 192G. Error channel OFF (add --use-errors to
# turn it on). Writes only runs/roman_pre_20261211/. To resume: add --resume /fred/oz480/aagrawal/roman/classifier/runs/roman_pre_20261211/last.pt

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
torchrun --standalone --nnodes=1 --nproc_per_node=4 train_pretrain.py --out /fred/oz480/aagrawal/roman/classifier/runs/roman_pre_20261211 --cache /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211 --encoder rope --d-model 128 --n-heads 8 --fold-layers 4 --cand-layers 2 --unf-layers 4 --n-harm 4 --batch 32 --lr 3e-4 --weight-decay 0.05 --warmup 1000 --val-frac 0.1 --seed 0 --fold-chunk 512 --amp --workers 6 --log-every 100 --mag-transform none --likelihood laplace --fvu-weight 1.0 --rank-weight 1.0 --rank-tau 0.1 --fvu-cap 5.0 --fvu-kind abs --side-dim 15 --normalize --ce-weight 1 --grad-checkpoint --mca-scores /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211/mca_scores.npz --mca-tau 1.0 --epochs 20
