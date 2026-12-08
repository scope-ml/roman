#!/bin/bash
# Build light curves and a SCOPE Parquet for each slim skycell once its catalogs are on disk.
# Usage: process_skycells.sh PYTHON TSV SLIMDIR OUTDIR FETCHLOG SKYCELL...
# Writes OUTDIR/${PREFIX}_<skycell>_f146.parquet; PREFIX defaults to roman.
set -u
PY=$1; TSV=$2; SLIM=$3; OUT=$4; LOG=$5; shift 5
PREFIX=${PREFIX:-roman}
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"
for sky in "$@"; do
  want=$(grep -c "_${sky}_" "$TSV")
  # Go ahead when every catalog is present or the fetch has finished (some may have failed)
  until [ "$(ls "$SLIM/$sky" 2>/dev/null | grep -c '_cat.parquet$')" -ge "$want" ] || grep -q '^\([0-9][0-9]*\)/\1 done' "$LOG"; do
    sleep 30
  done
  t=$(date +%s)
  if ! "$PY" -I "$SCRIPTS/var_pipeline.py" "$SLIM/$sky" --flux aper04_flux > "$SLIM/$sky/var_run.log" 2>&1; then
    echo "$sky: var_pipeline failed"; continue
  fi
  if ! "$PY" -I "$SCRIPTS/export_scope.py" "$SLIM/$sky" "$OUT/${PREFIX}_${sky}_f146.parquet"; then
    echo "$sky: export failed"; continue
  fi
  echo "$sky: done in $(( $(date +%s) - t )) s; $(sed -n 2p "$SLIM/$sky/var_run.log")"
done
