#!/bin/bash
#SBATCH --account=oz480
#SBATCH --job-name=cache_roman
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --array=0-1114%400
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/fred/oz480/aagrawal/roman/classifier/logs/cache_roman_%A_%a.out
#SBATCH --error=/fred/oz480/aagrawal/roman/classifier/logs/cache_roman_%A_%a.err
# Roman pretraining CACHE, step 1 of 2: one array task per row of roman_full_tasks_20261210.csv (1,115),
# build_cache_roman.py (Prof. Coughlin's light curves, read only, + our MCA top 50). COPY of roman_full_step1.sbatch (milan,
# 8 CPUs, 32 GB), changed: names, --time 01:00:00, command. Writes only cache_roman_20261211/ (task outputs; existing shards skipped).

set -euo pipefail
module purge
module load gcc/13.2.0 python/3.11.5
source /fred/oz480/aagrawal/scope-env/bin/activate
export OMP_NUM_THREADS=8
export PYTHONPATH=/fred/oz480/aagrawal/umn/scope-ml
cd /fred/oz480/aagrawal/roman/classifier
python build_cache_roman.py /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211 $SLURM_ARRAY_TASK_ID
