# Operator training, inference and validation

The owner asked for a composable architecture editor and an iterative workflow covering training, evaluation and model retention. Codex plans, implements, verifies and reviews this local product change under the existing delegation. Work started on 17 December 2026 in Asia/Shanghai on the [0.5.0.dev0 handoff](basics.md). The historical S study and its restricted data remain separate.

## Development plan

| Step | Deliverable | Evidence required |
| --- | --- | --- |
| 1 | Add an operator workspace alongside Equation to Results. Describe field contracts, reusable architectures, layer order, parameter counts and resource limits before training. | Construct and validate spectral, graph, branch/trunk and mixed stacks. Check shapes, serialization, mesh handling and NumPy inference against training implementations. Preserve existing model identities. |
| 2 | Define training data, split ownership, preprocessing, objective, optimizer, schedule, device and update scope. | Exercise generated and local data, independent splits, train-only statistics, rejected requests and deterministic initialization. Check memory and work limits. |
| 3 | Run training in a separate process with progress, training and validation curves, checkpoints, stop and recovery. | Compare interrupted and uninterrupted runs, exercise error paths, inspect live telemetry and validate CPU and available CUDA execution. |
| 4 | Provide inference without labels, configurable development diagnostics on ID and shifted inputs, and a loop back to training setup. | Check spatial and temporal metrics against direct calculations, show predictions and errors, compare trials and retain lineage when tuning a copy of the weights. |
| 5 | Freeze a candidate before independent evaluation, save an identifiable model, export reproducible records, reopen it in both workspaces and reclaim temporary data safely. | Verify protocol isolation, persistence, download contents, scoped cleanup and solver integration. Preserve all earlier models, jobs and fields. |
| 6 | Review, package and hand off. | Test the Python, HTTP and English browser journeys on desktop and narrow screens, run the regression suite and inspect a clean distribution. Review the exact product inventory in a separate pass. |

## Development budget

Use private copies under `.local/operator-01/` and an idle-session snapshot before switching local assets. Preserve unrelated work, old distributions and the current loopback port. Use the existing environment with one BLAS thread per process, up to four concurrent verification partitions, one small CUDA test at a time targeting less than 2 GiB and at most 2,000 optimization updates per experiment. Use bounded generated examples, local synthetic data fixtures and read-only copies of previous models. Bound solver smoke tests to 1,000 configurations per pass. Stop a case for nonfinite outputs, excessive allocations, wrong identities or split leakage. Diagnose failures before resuming. No production training, external upload, publication, paid computation, environment changes or sealed study data access is needed.

Validation loss determines checkpoint selection. Repeated ID and OOD development checks are for tuning. Only a fixed candidate and evaluation protocol may consume the separate final splits. Report the source, shift and sample counts. Smoke tests establish workflow and numerical behavior on their specified fixtures. They carry no general accuracy guarantee.

## Predeclared development checks

Use short-horizon CG trajectories on all eleven PDEBench families with four training and two validation inputs per family, two optimizer epochs and one development input per distribution. Hold physics fixed and query a different mesh. Require portable fields, disjoint whole trajectories, correct shapes, finite absolute diagnostics and matching serialized identities. Check all 85 existing default operators on structured and unstructured queries without fitting replacements. Compare the four stack designs on the same periodic advection development inputs using exact translation, 32 training pairs, eight validation pairs, 60 epochs of four updates and eight ID and eight shifted samples. Record development metrics without using any final observations to select a design. An independent small fixture checks the locked protocol. These are diagnostic examples with no confirmatory claim or extrapolation to client data.

## Additional review checks

Run a second smoke check at each family’s default physical horizon and resolution using the workspace’s recommended source and Fourier template with four training pairs, two validation pairs, two epochs and one check per distribution. Require that a fresh user can fit a model and obtain finite diagnostics. Limit this pass to 11 fits and 22 assessment queries. Verify that direct inference on both mesh types for every fitted model in the local directory agrees with the starting implementation on the same realization. Check the standalone wheel without PyTorch for inference. Keep the two extra local models outside distributions.

## Evidence and handoff

Codex implemented steps 1–6 and reviewed the exact product inventory in a separate pass on 17 December 2026 in Asia/Shanghai. Codex accepts 0.6.0.dev0 for private local development under owner delegation. See the [operator guide](../operators.md), [numerical and workflow evidence](../reports/operators.md) and [commands](../COMMANDS.md#operator-experiments).

- The working branch is `main` at `6714fa890f4155ee7f06198ca721a00a4b18d903` with pre-existing changes. All 168 previously accepted inventory entries matched. The private baseline preserved 234 files and 350 pending Git entries. The product change modifies 30 files and adds 35, including the plan and report. No commit, push, publication, installation or change to historical study state was authorized by this task.
- The reviewed inventory of 201 files has SHA-256 `15f9808de8635ee946cf70303e4dc1146c570b73d0a3ae5d4076905e4641e1bc`. It includes source, web assets, tests, scripts, examples, configuration, the architecture decision and the user guide with four captured figures. The inventory lives at `.local/operator-01/subject.sha256`. The separate `handoff.sha256` covers this card and the report to avoid self-reference.
- The review found and resolved silent reference changes in `workbench/static/operators.js`, incomplete header validation in `lab/benchmark.py` and missing checks on relabeled trajectories and re-imported weights in `lab/experiments.py`, `lab/storage.py` and `lab/worker.py`. Regressions cover failure, retry, cleanup and independent model assessment. The source and extracted wheel each passed 1,166 tests. The 11-family CPU and GPU runs and the matched advection comparison used generated data only.
- A test server restored 20 prior terminal jobs, 40 saved fields and 12 comparisons. All 113 stored responses matched. No demonstration jobs were submitted to the user's service. The restored service uses the original port and models directory. Existing 87 weight files stay unchanged. Only the 85 original default weights are copied into the private offline bundle.
- The local development wheel and source archive belong under `dist/`. The offline package is `.local/scientific-solvers/Scientific-Solvers-0.6.0.dev0.zip`. Distribution checks compare every source member and wheel RECORD digest. User trials, additional models, benchmark data and private snapshots are excluded. Historical distributions stay in place.

### Local verification record

The [report](../reports/operators.md#reproduction) lists the portable commands and environment. The private logs, launcher and replay checks use `B` set to the absolute path of `.local/operator-01`, `ROOT` set to the checkout and the single-thread environment in the report. The following additional checks ran from the reviewed tree using the existing Python environment. `review-wheel/wheel` is the unpacked wheel.

```sh
python -B "$B/test_training_device.py"
python -B "$B/check_recovery.py"
PYTHONPATH="$PWD/src" python -B "$B/doc_examples.py"
python -B "$B/check_defaults.py"
PYTHONPATH="$B/initial/src" python -B -P "$B/ports.py" old
PYTHONPATH="$B/review-wheel/wheel" python -B -P "$B/ports.py" new
PYTHONPATH="$B/review-wheel/wheel" python -B "$B/test_restart.py"
python -B "$B/review.py"
```

The private checks `exact-source.log`, `wheel-tests.log`, `wheel-fields.log`, `layout-check.log`, `wheel-ui.log`, `pilot-restore2.log`, `cli-final.log`, `restarted.log`, `cuda-final.log`, `cuda-families.log` and `operator-audit-final.json` retain the observed evidence. Use `sha256sum --quiet -c "$B/subject.sha256"` and `sha256sum --quiet -c "$B/handoff.sha256"` from the checkout to verify this handoff. No external benchmark or production accuracy claim is part of this acceptance.

Open [Operators](http://127.0.0.1:8765/#operators) and try [the training plan](../../examples/operator-advection.json) or open **Model library** for inference. The next bounded scientific check is to repeat the fixed protocol across independent training seeds on an authorized application dataset with a documented shift, keeping final labels sealed during selection.
