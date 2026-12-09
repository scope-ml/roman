#!/usr/bin/env bash
# Light curves, search and quality scores for one detector of one block of L2 exposure catalogs.
#
#   lightcurves/l2_detector.sh PY TSV SLIM OUT T0 T1 DETECTOR
#   lightcurves/l2_detector.sh .venv/bin/python m_l2.tsv l2 out/m_b1_wfi02 61373.9 61375.0 wfi02
#
# A 648-exposure dataset M detector needs about 9.5 GB, so four run in parallel in 64 GB.
# Skips l2_lc.py when <OUT>_lc.npz exists.
set -euo pipefail
py=$1 tsv=$2 slim=$3 out=$4 t0=$5 t1=$6 det=$7
here=$(cd "$(dirname "$0")/.." && pwd)
[[ -f ${out}_lc.npz ]] || "$py" "$here/lightcurves/l2_lc.py" "$tsv" "$slim" "$t0" "$t1" "$out" --dets "$det" > "${out}.log" 2>&1
"$py" "$here/lightcurves/l2_find.py" "$out" --plot 0 --pointing "$tsv" >> "${out}.log" 2>&1
"$py" "$here/vetting/l2_quality.py" "$out" >> "${out}.log" 2>&1
echo "$det $(grep -c . "${out}_cand.csv") candidate rows"
