# Scientific Solvers CPU toolbox

Run from the root of a source checkout with the [existing environment](runtime-checklist.md). Use one real double-precision MPI rank. No package installation is required for the commands below. The package core remains free of scientific imports. The native and learning integrations have separate requirements.

| Family | Input parameters | Detached field | Classical dependency |
|---|---|---|---|
| [Poisson](hybrid-routes.md) | A, beta, kappa, L, b | P1 scalar values on reference triangles | DOLFINx, PETSc, NumPy |
| [Heat](heat-routes.md) | A, beta, kappa, L, b | Four P1 checkpoints on reference triangles | DOLFINx, PETSc, NumPy |
| [Transport](transport-routes.md) | A, beta, c, phase, L, gamma | Four P0 cell-average checkpoints with physical edges | NumPy |

The operator paths use PyTorch and selected private checkpoints. The primary method names are `classical`, `neural`, `corrected` and `hybrid`. The latter runs the complete hybrid. Corrected uses an unconditional global numerical correction. Each problem has its own mathematical solver and neural provider signature. [The benchmark adapter](../../src/scientific_solvers/benchmark.py) supports only these three smooth comparison families.

## Run examples

```sh
conda activate scientific-solvers
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B examples/solve.py poisson classical
python -B examples/solve.py heat classical
python -B examples/solve.py transport classical
for family in poisson heat transport; do
    python -B examples/solve.py "$family" hybrid --weights ".local/s11-$family-01/selected.pt"
done
```

[The example](../../examples/solve.py) has a built-in physical input for each family. Supply the entire parameter map to override it. Use a fresh private destination to save fields. The writer refuses to overwrite an existing result.

```sh
mkdir -m 700 .local/example-query
python -B examples/solve.py transport hybrid \
  --parameters '{"A":1.0,"beta":0.1,"L":1.4,"phase":0.125,"gamma":0.0,"c":-1.0}' \
  --weights .local/s11-transport-01/selected.pt \
  --output .local/example-query/transport.json
```

A different checkpoint location is allowed. To use the prepared contracts elsewhere set `--contracts` to the directory containing the model, calibration and policy manifests. Check the trusted source and package origin first. The loader compares file digests, model identity, training membership, selection and preprocessing. Editing solver sources or calibrations requires a new reviewed binding. A hash binds bytes and cannot attest to the identity of their author.

## Use from Python

```python
from pathlib import Path
from scientific_solvers.benchmark import load_operator, run_case

p = dict(A=1.0, beta=-0.1, L=1.0, kappa=0.05, b=0.0)
op = load_operator(
    "heat",
    Path(".local/s11-heat-01/selected.pt"),
    contracts=Path("research/contracts"),
)
result = run_case("heat", p, "hybrid", op)
print(result["execution"]["status"], result["wall_seconds"])
print(result["execution"]["details"]["actions"])
```

An omitted operator works for classical queries. Input maps use finite nondimensional physical scalars. See the [benchmark definitions](../benchmarks/README.md) for ranges and assumptions. Use reference P1 coordinates (ξ,y) with physical map (Lξ,y). For P0 the edges already include L. Transient time rows are [0, 0.0625, 0.125, 0.25]. The steady output has an empty time list and one row. All outputs have independent CPU storage and no autograd graph. The public learning path uses inference mode on CPU. No GPU transfer, field extrapolation, differentiation, long-time or distributed solve is promised.

For lower-level use import `solve_poisson`, `solve_heat` or `solve_transport` from the corresponding `scientific_solvers.coordinated_*` module. Those functions accept cooperative cancellation, explicit budgets and family-specific callbacks. Their documentation describes legacy P1 solutions versus transient dictionaries and exact array requirements.

## Interpret the record

The outer wall clock includes physical parameter handling and conversion to detached Python fields. It excludes loading, JSON encoding, persistence and offline measurement. Within it, use the execution report's disjoint stage clocks, other time and remaining adapter time. Nested PETSc and exchange durations describe components. Adding them again double counts work.

Check execution before using the field. Failed, timed-out and cancelled queries have no complete field. A transient diagnostic prefix may appear in the evidence. A hybrid that returned a field with runtime validation FAIL did not accept that field. Successful runs leave reference validation UNVERIFIED. Only an authorized, separate offline measurement can assess accuracy. A runtime ACCEPT is a policy action. The [research matrix](research-matrix.md) defines the development assessment and stress controls.

Reproduce the isolated integration checks using `research/evidence/S23/check-01.md`. The development process receives the exact package source, selected models and small manifests. The [offline assessment](../../src/scientific_solvers/physical_metrics.py) works in a different process after prediction.
