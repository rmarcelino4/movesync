#!/usr/bin/env bash
# Process every match of both datasets with the base configuration.
# Usage: scripts/run_all.sh  (paths relative to the movesync folder)
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
F=${SKILLCORNER_FOOTBALL:-../opendata-master/data}; B=${SKILLCORNER_BASKETBALL:-../opendata-basketball-main/data}
for d in $F/matches/*/; do
  id=$(basename $d); [ -f outputs/football/$id/pairs.parquet ] && continue
  echo "== football $id"; $PY -m movesync.cli football "$d" --out outputs --window 2 --cmin 0.99 2>&1 | tail -1
done
for d in $B/matches/*/; do
  id=$(basename $d); [ -f outputs/basketball/$id/pairs.parquet ] && continue
  echo "== basketball $id"; $PY -m movesync.cli basketball "$d" --out outputs --window 2 --cmin 0.99 2>&1 | tail -1
done
echo "ALL DONE $(date)"
