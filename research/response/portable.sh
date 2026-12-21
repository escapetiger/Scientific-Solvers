#!/usr/bin/env bash
# Rebuild the standalone experiment without private controls or saved models.
set -euo pipefail
umask 077
if [[ $# != 1 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage from the repository root: bash research/response/portable.sh NEW_RUN_NAME" >&2
    exit 2
fi
root="$(pwd -P)"
out="$root/.local/$1"
x=research/response
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
test -f "$x/portable.py"
mkdir -p "$root/.local"
mkdir "$out"
git archive 6714fa890f4155ee7f06198ca721a00a4b18d903 src/scientific_solvers | tar -xf - -C "$out"

# Use only the historical sampler to reproduce the pinned parameter rosters.
export PYTHONPATH="$out/src:$root"
python -B "$x/roster.py" "$out/groups"
python -B "$x/corners.py" "$out" plan
python -B "$x/reference.py" "$out" fresh

# Training, FEM, prediction and the independent assessment use only the product.
export PYTHONPATH="$root/src:$root"
python -B "$x/training.py" "$out/groups" "$out/fit"
python -B "$x/portable.py" --root "$out" --full --save "$out/measurements.jsonl"
echo "Measurements in $out/measurements.jsonl"
