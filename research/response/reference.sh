#!/usr/bin/env bash
# Run after the comparison replay, using its pinned physical cases and fields.
set -euo pipefail
umask 077
if [[ $# != 1 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage from the repository root: bash research/response/reference.sh RUN_NAME" >&2
    exit 2
fi
root="$(pwd -P)"
out="$root/.local/$1"
x=research/response
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
product="$root/src:$root"
study="$out/src:$root"
cpu="${REPLAY_CPU:-2}"
sha256sum --quiet -c "$out/experiment.sha256" "$out/artifacts.sha256"
test ! -e "$out/reference"
sha256sum examples/parameterized.py "$x"/reference.{md,py,sh} >"$out/reference.sha256"

measure() {
    local tag=$1
    export PYTHONPATH=$2
    shift 2
    echo "Running $tag"
    taskset --cpu-list "$cpu" /usr/bin/time -v -o "$out/reference-$tag-time.log" timeout 900 \
        python -Bu "$x/reference.py" "$out" "$@" | tee "$out/reference-$tag.log"
    awk '/Maximum resident set size/ {exit !($NF < 2097152)}' "$out/reference-$tag-time.log"
}

measure fresh "$study" fresh
for split in pilot confirm-1 replicate-1 corners reference-1; do
    measure "run-$split" "$product" run "$split"
    measure "score-$split" "$study" score "$split"
    measure "check-$split" "$product" check "$split"
    sha256sum --quiet -c "$out/reference.sha256" "$out/experiment.sha256"
done
