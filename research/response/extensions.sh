#!/usr/bin/env bash
# Run the two perturbation studies and recheck all outputs after reference.sh.
set -euo pipefail
umask 077
if [[ $# != 1 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage from the repository root: bash research/response/extensions.sh RUN_NAME" >&2
    exit 2
fi
root="$(pwd -P)"
out="$root/.local/$1"
x=research/response
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
study="$out/src:$root"
product="$root/src:$root"
cpu="${REPLAY_CPU:-2}"
test -f "$out/reference/reference-1/checks.jsonl"
test ! -e "$out/faults"
test ! -e "$out/guard"
sha256sum --quiet -c "$out/experiment.sha256" "$out/reference.sha256" "$out/artifacts.sha256"
sha256sum "$x"/{review,summarize,guard,faults}.py "$x"/{guard,faults}.md "$x/extensions.sh" >"$out/extensions.sha256"
mkdir "$out/guard"

measure() {
    local tag=$1
    export PYTHONPATH=$2
    shift 2
    echo "Running $tag"
    taskset --cpu-list "$cpu" /usr/bin/time -v -o "$out/$tag-time.log" timeout 900 \
        python -Bu "$@" | tee "$out/$tag.log"
    awk '/Maximum resident set size/ {exit !($NF < 2097152)}' "$out/$tag-time.log"
}

measure faults-run "$study" "$x/faults.py" "$out" run
measure faults-score "$study" "$x/faults.py" "$out" score
measure faults-check "$product" "$x/faults.py" "$out" check
measure guard-run "$study" "$x/guard.py" "$out" "$out/guard" run
measure guard-recover "$product" "$x/guard.py" "$out" "$out/guard" recover
measure guard-score "$study" "$x/guard.py" "$out" "$out/guard" score
measure guard-check "$product" "$x/guard.py" "$out" "$out/guard" check
measure aggregate "$product" "$x/summarize.py" "$out" "$out/tables"
cp "$out/faults/faults.csv" "$out/guard/guard.csv" "$out/guard/previous.csv" "$out/tables/"
sha256sum --quiet -c "$out/experiment.sha256" "$out/reference.sha256" "$out/extensions.sha256" "$out/artifacts.sha256"
echo "Verified $out/tables"
