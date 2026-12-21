#!/usr/bin/env bash
# Regenerate the selected operators inside an extracted, verified local kit.
set -euo pipefail
umask 077
if [[ $# != 1 ]]; then
    echo "Usage from the kit root: bash research/response/retrain.sh NEW_DIRECTORY" >&2
    exit 2
fi
root="$(pwd -P)"
x=research/response
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
sha256sum --quiet -c SHA256SUMS
mkdir -- "$1"
out="$(realpath -- "$1")"
PYTHONPATH="$root/src" python -B "$x/training.py" groups "$out/fit"
PYTHONPATH="$root/src" python -B "$x/envelope.py" "$out/fit" >"$out/envelope.json"
cmp envelope.json "$out/envelope.json"
PYTHONPATH="$root/study:$root" python -B "$x/calibrate.py" groups "$out/fit" "$out/gate"
cmp gate/policy.json "$out/gate/policy.json"
PYTHONPATH="$root/study:$root" python -B "$x/demo.py" --root "$out" --method all
