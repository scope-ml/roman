#!/bin/bash
#SBATCH --account=oz480
#SBATCH --job-name=roman_ft
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-4
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=/fred/oz480/aagrawal/roman/classifier/logs/roman_ft_%A_%a.out
#SBATCH --error=/fred/oz480/aagrawal/roman/classifier/logs/roman_ft_%A_%a.err
# Roman FINE-TUNING: 5 folds x seed 0, 100 epochs, from the Roman pretrained model. Side inputs: colours ON,
# parallax OFF, latitude OFF (defaults; --use-parallax / --use-latitude with --side-table to turn on). Labels = our catalogue
# truth set (labels_truth_20261211.csv; Orcus labels can be appended in the same format). COPY of classifier/finetune2/jobs/
# ft2_train.sbatch (1 A100, 8 CPUs, 64 GB, 8 h, 100 epochs, --period-harmonics exact, --amp), changed: names, --array 0-4,
# code src_roman_ft / src_roman_pre, inputs. Writes only runs/roman_ft_20261211/fold{K}/.

set -euo pipefail
module purge
module load cuda/12.0.0
module load gcc/13.2.0 python/3.11.5
source /fred/oz480/aagrawal/scope-env/bin/activate
export OMP_NUM_THREADS=8
export PYTHONPATH=/fred/oz480/aagrawal/umn/scope-ml
cd /fred/oz480/aagrawal/roman/classifier
K=$SLURM_ARRAY_TASK_ID
OUT=/fred/oz480/aagrawal/roman/classifier/runs/roman_ft_20261211/fold$K
test ! -e $OUT/best.pt
nvidia-smi --query-gpu=name --format=csv,noheader
python -m src_roman_ft.train --table /fred/oz480/aagrawal/roman/classifier/labels_truth_20261211.csv --cache /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211 --pretrained /fred/oz480/aagrawal/roman/classifier/runs/roman_pre_20261211/best.pt \
    --src /fred/oz480/aagrawal/roman/classifier/src_roman_pre --epochs 100 --period-harmonics exact --amp --workers 6 --split-mode random --seed 0 --fold $K --out $OUT
