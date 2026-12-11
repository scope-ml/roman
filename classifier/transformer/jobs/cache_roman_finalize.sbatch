#!/bin/bash
#SBATCH --account=oz480
#SBATCH --job-name=cache_roman_fin
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=/fred/oz480/aagrawal/roman/classifier/logs/cache_roman_fin_%A_%a.out
#SBATCH --error=/fred/oz480/aagrawal/roman/classifier/logs/cache_roman_fin_%A_%a.err
# Roman pretraining CACHE, step 2 of 2, after cache_roman.sbatch: meta.json, ids.parquet, mca_scores.npz;
# then the fine-tuning labels from our truth set (make_labels_roman.py) and the side table (galactic latitude; parallax empty
# until a Gaia match is given). COPY of cache_roman.sbatch, changed: no array, --mem 64G, command. Writes only inside
# cache_roman_20261211/ plus labels_truth_20261211.csv and side_roman_20261211.parquet.

set -euo pipefail
module purge
module load gcc/13.2.0 python/3.11.5
source /fred/oz480/aagrawal/scope-env/bin/activate
export OMP_NUM_THREADS=8
export PYTHONPATH=/fred/oz480/aagrawal/umn/scope-ml
cd /fred/oz480/aagrawal/roman/classifier
python build_cache_roman.py /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211 --finalize
python make_labels_roman.py /fred/oz480/aagrawal/roman/truth/truth_20261210_nolpv/truth_all.csv /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211/ids.parquet /fred/oz480/aagrawal/roman/classifier/labels_truth_20261211.csv
python make_side_table_roman.py /fred/oz480/aagrawal/roman/classifier/cache_roman_20261211/ids.parquet /fred/oz480/aagrawal/roman/classifier/side_roman_20261211.parquet
