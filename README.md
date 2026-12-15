# Scientific Solvers

A Python research toolbox for studying accuracy, latency and reliability in classical, neural and hybrid PDE solving.

[Toolbox guide](docs/development/toolbox.md) · [Research report](docs/reports/final-research.md) · [PDF](docs/reports/final-research.pdf) · [Offline comparison](docs/reports/study-explorer.html) · [Reproduction](docs/reports/reproduction.md)

## Solve a problem

The [three benchmarks](docs/benchmarks/README.md) cover elliptic Poisson, parabolic heat and periodic linear transport. Each offers a classical solver, a trained spectral operator, a global numerical correction and a reliability-driven hybrid. The hybrid records acceptance, local work, correction and fallback. Assess final accuracy offline.

Use the existing serial CPU environment. The transport example uses NumPy. Poisson and heat use real double precision DOLFINx and PETSc. The learned routes require PyTorch and the matching private checkpoints.

```sh
conda activate scientific-solvers
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B examples/solve.py transport classical
python -B examples/solve.py poisson classical
python -B examples/solve.py heat classical
for family in poisson heat transport; do
    python -B examples/solve.py "$family" hybrid --weights ".local/s11-$family-01/selected.pt"
done
```

See the [Python interface and field conventions](docs/development/toolbox.md), [training and selection](docs/reports/interim-1.md) and [hybrid algorithms](docs/reports/interim-2.md). The [local replay guide](docs/delivery/local-replay.md) covers the six-part private kit and the interactive field viewer at `.local/study-main-01/fields/index.html`. Use a browser to open each offline HTML file.

## What the study found

The [paired study](research/rehearsal/README.md) used 768 independent development groups across three equations and four populations per equation. The proposed relative error limits were 5% in distribution and 10% for each separate shift.

| Route | Cases meeting the limit | Populations with all 64 cases meeting the limit |
|---|---:|---:|
| Classical | 768/768 | 12/12 |
| Neural | 612/768 | 7/12 |
| Global correction | 768/768 | 12/12 |
| Full hybrid | 768/768 | 12/12 |

The hybrid accepted 189 queries directly and corrected 579. In-distribution heat was the only population with a lower paired median warm latency than classical. Its estimated cost crossover was 43,754 queries in one retained process on this host. See the [per-population results](research/rehearsal/results/quality.csv), [paired contrasts](research/rehearsal/results/effects.csv) and [lifecycle costs](research/rehearsal/results/cost.csv) for the limits of these findings.

Two additional mechanism tests were interrupted. Their missing outcomes remain in the denominators and the two incomplete cost projections are withheld. All 36 forced events are [reported separately](research/rehearsal/results/stress.csv). The [proposed test conditions](docs/project/test-schedule-v2.md) remain unsigned and official labels remain sealed.

## Development and verification

Use Python 3.14 and the existing [scientific environment](docs/development/environment.md). The core has no mandatory runtime dependencies. The [development OS](docs/OS.md) and [evidence review](docs/delivery/development-review.md) run with the standard library.

```sh
tools/ss-os validate
tools/ss-os cover G2
PYTHONPATH=tools python -S -B -m study.review
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
```

Use [current status](docs/STATUS.md), [the plan](docs/project/roadmap.md) and [task cards](docs/tasks/solo-work.md) for scope. In the Git checkout run `git status --short`, `tools/ss-os next` and `tools/ss-os context build S25` for the formal handoff. Follow the [workflow](docs/development/workflow.md) for evidence, recovery and review. Local engineering evidence and [external delivery](docs/delivery/review.md) have separate records.

The [command registry](docs/COMMANDS.md) also covers the four-grid Poisson refinement example, two-producer records and earlier DeepONet pilot. See [pilot limitations](docs/reports/pilot-baseline.md) for its narrower scope.
