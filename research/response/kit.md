# Scientific Solvers 0.8.0.dev0 · local accuracy demonstration

Use this copy for internal development. It contains the product sources, three fitted responses, synthetic development inputs, selected summary tables and a separate frozen research solver. It contains no client document, reserved test observations, previous control weights, web history or personal trials. The standard wheel does not contain study code or learned weights.

## Quick start

From the extracted directory use the existing Python 3.14 environment. The tested host used NumPy 2.5.4 and SciPy 1.18.1. Read the numerical guide and its figure in `docs/response.md`.

```sh
sha256sum --quiet -c SHA256SUMS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PYTHONPATH=src python -B -m examples.parameterized --fit fit
```

The first demonstration solves three physical problems using both the current finite element library and the standalone neural operators. Add `--save fields.npz` to store arrays in a new file. The methods have different spatial coefficients. The script compares nodal values or cell averages.

## Repeat the standalone accuracy check

Run either command below with the same product dependencies. The first uses 96 pilot cases. The second runs both methods on all 3,852 development inputs and saves the measured continuous relative errors at every required time. Outputs are grouped by problem family, cohort and input population. A changed input roster, wrong checkpoint, missing field or failed limit gives a nonzero exit.

```sh
PYTHONPATH=src:. python -B research/response/portable.py
PYTHONPATH=src:. python -B research/response/portable.py --full --save measurements.jsonl
```

These are tighter development checks of 0.5% for ID and 1% for shifted problems. They include the 96 pilot, 1,536 matched, 1,836 stress and 384 further inputs. The check uses the separate integration method that was compared with the archived quadrature rules. It does not involve the historical controls or partitioned solver.

## Complete partitioned demonstration

This path needs the historical numerical environment with DOLFINx 0.11, PETSc, MPI and the associated Python bindings, in addition to the product dependencies. Use one Linux CPU rank. The commands below put the research solver at revision `6714fa890f4155ee7f06198ca721a00a4b18d903` on a separate import path for each invocation.

```sh
PYTHONPATH=study:. python -B research/response/demo.py
PYTHONPATH=study:. python -B research/response/demo.py --method all --save outputs
PYTHONPATH=study:. python -B research/response/demo.py --family transport --case combined
```

By default the second demonstration solves 15 deterministic development problems with the complete hybrid. All four routes give 60 outputs. An existing output directory is refused. Each field is JSON. For Poisson and heat, multiply the first coordinate in the unit-square storage mesh by the parameter `L`. Transport edges are in physical units. `summary.json` includes the input parameters, model digest if applicable, runtime actions, costs, physical errors, norms and offline verdict. A failed or unverified output causes a nonzero exit.

## Transport recovery

For the additional periodic error check, run this command from the kit root.

```sh
PYTHONPATH=src:. python -B research/response/recovery.py --save recovery.json
```

The script generates a partitioned candidate in an isolated study process, checks the entire trajectory in the product and permits one projected DG solve on a missing or inaccurate candidate. It then measures the returned field independently. Try `--case id` or `--state reverse` for a specific input or fault. `guard.csv` records recovery trials and `previous.csv` checks the estimates on saved fields. `faults.csv` retains the original policy for comparison. These files are in `research/response/`.

## Rebuild the models

The optional local reproduction step below rebuilds 36 candidates from 128 ID groups per family, selects on 32 disjoint ID groups, checks the weight-specific interval calculations, calibrates on another 64 independent ID problems and reruns the demonstration.

```sh
bash research/response/retrain.sh retrained
```

It requires the original software and arithmetic behavior for exact digest identity. A different BLAS, compiler or machine can change the weights or scores. Keep a mismatch for investigation. The original weights remain intact. This demonstration does not regenerate the prior model comparison, private timing logs or test surfaces. Use the full repository protocol for the original experiment.

## Reading the observations

`research/response/results.json` reports both 768-problem development draws, the pilot and interventions, a separate 1,836-problem stress check and a P1 mesh study. The CSV files use ratios, so 0.05 means 5%. In `cells.csv` and `references.csv` check each family and input group separately. `times.csv` and `stages.csv` use milliseconds. `spectra.csv` covers a different periodic P1 problem.

The thresholds are proposed. All measurements here concern smooth low-mode problems or the explicitly separate P1 stress inputs. The kit is for local research. It grants no final-test access, client acceptance or external distribution rights.
