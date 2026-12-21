#!/usr/bin/env bash
# Full development replay with private control weights. Never open final fields.
set -euo pipefail
umask 077
if [[ $# != 1 || ! "$1" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "Usage from the repository root: bash research/response/reproduce.sh NEW_RUN_NAME" >&2
    exit 2
fi
root="$(pwd -P)"
out="$root/.local/$1"
x=research/response
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
cpu="${REPLAY_CPU:-2}"
product="$root/src"
study="$out/src:$root"
test -f "$x/matrix.py"
for f in poisson heat transport; do test -r ".local/s11-$f-01/selected.pt"; done
test -r ".local/accuracy-02/models/.operators/runs/bb2141cfba0b9335526ba9078bd4ba77/weights-80.npz"
mkdir "$out"
git archive 6714fa890f4155ee7f06198ca721a00a4b18d903 src/scientific_solvers | tar -xf - -C "$out"

measure() {
    local tag=$1
    export PYTHONPATH=$2
    shift 2
    echo "Running $tag" >&2
    taskset --cpu-list "$cpu" /usr/bin/time -v -o "$out/$tag-time.log" timeout 1500 python -Bu "$@" 2>"$out/$tag-stderr.log" || {
        cat "$out/$tag-stderr.log" >&2
        return 1
    }
    awk '/Maximum resident set size/ {exit !($NF < 2097152)}' "$out/$tag-time.log"
}

sha256sum "$x"/{adaptive,bridge,calibrate,corners,envelope,independent,matrix,roster,score,spectra,training}.py \
    "$x"/{plan,challenge,adaptive,analysis}.md "$x/reproduce.sh" >"$out/experiment.sha256"
find src/scientific_solvers "$out/src/scientific_solvers" -type f -name '*.py' -print0 | \
    LC_ALL=C sort -z | xargs -0 sha256sum >>"$out/experiment.sha256"
measure roster "$study" "$x/roster.py" "$out/groups" | tee "$out/roster.log"
measure fit "$product" "$x/training.py" "$out/groups" "$out/fit" | tee "$out/fit.log"
measure calibrate "$study" "$x/calibrate.py" "$out/groups" "$out/fit" "$out/gate" | tee "$out/calibrate.log"
measure envelope "$product" "$x/envelope.py" "$out/fit" >"$out/envelope.json"
sha256sum "$out"/gate/*.json "$out"/fit/*.json "$out"/groups/*.json "$out/envelope.json" >"$out/artifacts.sha256"
for s in pilot ablation interventions confirm-1 replicate-1; do
    sha256sum --quiet -c "$out/experiment.sha256" "$out/artifacts.sha256"
    measure "$s" "$study" "$x/matrix.py" "$out" "$s" "$out/$s" | tee "$out/$s.log"
    measure "score-$s" "$study" "$x/score.py" "$out" "$out/$s" "$out/$s-scores.jsonl" >"$out/score-$s.log"
    head -n 2 "$out/score-$s.log"
done
for s in plan run score; do
    measure "corners-$s" "$study" "$x/corners.py" "$out" "$s" | tee "$out/corners-$s.log"
done
for s in pilot confirm-1 replicate-1 corners; do
    measure "check-$s" "$product" "$x/independent.py" "$out" "$out/envelope.json" "$s" "$out/check-$s.jsonl" | tee "$out/check-$s.log"
done

for seed in 20261221 20261222; do
    if [[ "$seed" == 20261221 ]]; then
        tag=spectra
        grids=(1 2 4 8)
    else
        tag=spec-replica
        grids=(4)
    fi
    measure "$tag-0" "$product" "$x/spectra.py" --seed "$seed" >"$out/$tag-0.jsonl"
    for q in "${grids[@]}"; do
        measure "$tag-$q" "$product" "$x/spectra.py" --seed "$seed" --fit "$out/fit" --refinement "$q" >"$out/$tag-$q.jsonl"
    done
done
measure adaptive "$product" "$x/adaptive.py" "$out" "$out/adaptive.jsonl" | tee "$out/adaptive.log"
sha256sum --quiet -c "$out/experiment.sha256" "$out/artifacts.sha256"
echo "Replayed in $out"
