# Local three-family demonstration

Run from the root of the private checkout. This exercise reads only the training example or runs an inference replay in each process. It leaves calibration and final data closed. Use the [comparison protocol](../reports/stage1-comparison.md) for a classical and neural comparison with independent offline scoring.

## Prerequisites

Use the existing `scientific-solvers` Conda environment. Activate it with `conda activate scientific-solvers` in a Conda-enabled shell. No package installation is required for these source examples. For an authorized new installation see the [runtime checklist](runtime-checklist.md) and [reconstruction procedure](reconstruction.md). The workflow relies on a compatible Linux x86-64 Python 3.14 environment. The data reader uses the standard library. The inference example additionally needs the tested CPU operations of PyTorch. The current build links CUDA runtime libraries. The comparison also needs the native CPU stack and Bubblewrap. Fresh installation of the current wheel, another platform, alternate GPU hosts and client reproduction are unverified.

The [reference manifest](../../research/contracts/stage1-datasets.json) binds the local store at `.local/s10-01`. The [model manifest](../../research/contracts/stage1-models.json) identifies the three private trial directories containing selected weights and examples. A source tree alone cannot replay private artifacts. For separate authorized regeneration see [data commands](stage1-datasets.md) and [training commands](stage1-models.md). Regenerated timings and digests can differ. Keep revisions separate.

## Run the examples

[The demonstration script](../../examples/stage1.py) takes a family and an operation. The negative test deliberately reverses heat checkpoint times and requires exit 2 with the expected message.

```sh
set -e
for family in poisson heat transport; do
    PYTHONPATH=src python -B examples/stage1.py "$family" train-field
    PYTHONPATH=src OMP_NUM_THREADS=1 python -B examples/stage1.py "$family" infer
done
if message=$(PYTHONPATH=src python -B examples/stage1.py heat bad-time 2>&1); then
    exit 1
else
    test "$?" -eq 2
    printf '%s\n' "$message" | grep -F 'Expected increasing physical times'
fi
```

| Family | First training field | Inference shape |
|---|---|---|
| Poisson | One P1 field with 4225 vertex values | (4225,) |
| Heat | Four P1 snapshots with 1089 values each | (4, 1089) |
| Transport | Four P0 snapshots with 512 cell averages each | (4, 512) |

`train-field` validates the completion, normalization, role and field digests and prints dimensions only. `infer` verifies the model and saved example, evaluates at the query points or cell edges, and compares with the saved **prediction** at absolute tolerance 1e-12 and zero relative tolerance. Checkpoint agreement tests reproducibility. Accuracy remains UNVERIFIED in this example. The inference call returns owned detached CPU float64 values. The physical time axis precedes the field axis for trajectories. Steady predictions have no time axis. Shape, boundary and invalid-input checks are in the [numerical tests](../../tests/test_spectral_torch.py).

For a fresh-process replay with only a read-only trial directory mounted alongside software, use the reload command in the [training guide](stage1-models.md). For regression checks run the core and numerical commands in the [registry](../COMMANDS.md). Review errors and skips explicitly. Keep local verification separate from the client's witnessed replay.
