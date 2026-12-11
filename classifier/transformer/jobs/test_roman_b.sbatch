#!/bin/bash
#SBATCH --account=oz480
#SBATCH --job-name=test_roman_b
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fred/oz480/aagrawal/roman/classifier/logs/test_roman_b_%A_%a.out
#SBATCH --error=/fred/oz480/aagrawal/roman/classifier/logs/test_roman_b_%A_%a.err
# COPY of test_roman.sbatch running test_roman_b.py (fixed final check). Earlier:
# Roman classifier TEST: tiny synthetic CPU test of the whole chain (units, 1-epoch pretraining with the
# error channel, 1-epoch fine-tuning with all side inputs and with defaults, classify_roman). COPY of roman_full_step1.sbatch
# (milan, 8 CPUs, 32 GB, scope-env), changed: names, no array, --time 01:00:00, command. Writes only test_runs/<time>/.

set -euo pipefail
module purge
module load gcc/13.2.0 python/3.11.5
source /fred/oz480/aagrawal/scope-env/bin/activate
export OMP_NUM_THREADS=8
export PYTHONPATH=/fred/oz480/aagrawal/umn/scope-ml
cd /fred/oz480/aagrawal/roman/classifier
python test_roman_b.py
