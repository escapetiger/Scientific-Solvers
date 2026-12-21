# Four workspaces · integration and numerical checks

This report covers Scientific Solvers 0.7.0.dev0 on 17 December 2026. The [usage guide](../workspaces.md) describes the workflows. The [task card](../tasks/workspaces.md) records the plan, mesh amendment, review and handoff.

The tests ask whether the same component retains its numerical meaning when reused. They also check how much coverage a comparison actually has. All PDE data in this check are generated examples or synthetic files. No published solution labels, historical study observations or final test partitions were used to select a model, limit or method.

## One scheme, one model and two strategies

The [example](../../examples/workspaces.py) solves periodic advection on [0, 1] to time 0.25 on 16 intervals with five saved frames. Its [data plan](../../examples/scheme-data.json) uses DG of degree 2, seed 811, eight training pairs, two validation pairs and two extra development pairs each for the original and shifted distributions. Vertex observations average incident DG traces with cell-volume weights. The transient initial state is copied from the query. The simulation retains its native DG coefficients.

Training uses three CPU epochs, batch size four, training seed 1702 and the best validation checkpoint. The comparison uses generated inputs with seeds 11 and 19. The field predictor and both routes pin exactly the same weights. The input gate uses a standardized RMS limit of 2.0. The agreement gate uses a space-time relative L² limit of 0.10 with DG as its control. Every reported score below uses a **separate** first-order continuous FEM control at the final time.

| Participant | Mean final relative L² gap from CG1 | Scored inputs |
| --- | ---: | ---: |
| DG, degree 2 | 0.0405323 | 2/2 |
| Field operator | 0.623451 | 2/2 |
| Input gate | 0.623451 | 2/2 |
| Agreement gate | 0.0405323 | 2/2 |

An input inside the chosen RMS limit can still give a poor prediction. The agreement gate here also incurs the cost of the classical solve. Neither threshold has been calibrated. These differences describe agreement with CG1 on a short example and cannot establish accuracy, optimality or speedup.

## Numerical equivalence across components

The [audit](../../scripts/check_workspaces.py) checks all eleven application families on both structured and unstructured meshes. Default-family queries use input seed 910501, mesh seed 4501 and 16, 8 or 3 intervals per axis for dimensions 1, 2 or 3. Each transient case uses its normal duration with five saved frames. Each steady case has one frame.

* Each of the 22 DG1 training trajectories used the same input as a direct DG1 solve. Every positive-time or steady observation was array-equal to the defined nodal reduction. Initial states were compared separately.
* On these 22 inputs the fitted models' standardized RMS values ranged from 0.671498 to 1.084537. With limits of 0 and 10¹², both routing rules returned the classical and predicted fields respectively in all 44 pairs. The 88 routed fields matched direct outputs, mesh and time coordinates. Values and native coefficients used absolute and relative tolerances of 10⁻¹². The limiting values serve only to exercise both branches.
* A separate CPU regression exercised short fits for all eleven families, inference with all 85 prepared models and the operator architecture checks. The [operator report](operators.md) describes the limitations of the development examples and the independent test protocol.

The short DG2 example also ran once on a local NVIDIA GeForce RTX 3060 Laptop GPU. Its selected checkpoint produced eight finite fields across two seeds and four participants. In a fresh interpreter with PyTorch, h5py and meshio disabled, the same numeric checkpoint ran on CPU for an unstructured advection query (seed 231, mesh seed 1817). Both rules returned DG at limit zero and the predicted field at 10¹², matching direct components at 10⁻¹² tolerances. The same process successfully generated DG2 trajectories on the unstructured grid. This checks portability of a selected model, without assuming identical weights from independent fits on different devices.

## Preset coverage

The catalogue has 375 filenames covering 85 distinct fitted-physics signatures. The checks reconstruct every preset, confirm a compatible model and run one representative per signature on each mesh type. They solve generated initial conditions including the source profile and parameters of the selected preset. They do not reproduce archived trajectories.

Each input uses two studies. One runs CG1, DG1, the fitted field model and all-cells NOEM. The second runs the two gates with DG1 and the same fitted field weights. Both studies compute a shared CG1 control independently. The score is the largest absolute final spatial L² difference over the physical fields. Control norms, material variables and physical units differ by equation, so the scores are reported separately. These tests check native fields, weight fingerprints, participant ordering, finite scores, action selection and setup and CSV export. They impose no cross-equation accuracy threshold.

The first run completed 168 of 170 mesh and preset pairs. Both three-interval BlastWave grids had no vertex inside the prescribed ball of normalized radius 0.05. Both attempts failed before the second study. The closest distances from the center were 0.288675 and 0.240521 for the structured and unstructured grids. The negative test remains in the HTTP suite. Opening this configuration now exposes mesh settings and blocks execution until the input is resolved.

The repeat uses the default four intervals for BlastWave only. The nearest distances are 0 and 0.038094. This ensures support of the initial data and says nothing about spatial convergence. The physics, profiles, seeds, methods and routing limits are unchanged.

The repeat completed **170/170 inputs, 340 studies and 1,020 participant fields**. Each study also ran its own common control. The 168 unaffected inputs reproduced the original scores and routing choices exactly. The [per-case table](workspaces-sweep.csv) records filenames, mesh, resolution, horizon sample count, model fingerprint, limits, diagnostic values, decisions and scores. A blank gate value denotes an undefined ratio. No failures were excluded.

| Route | Returned predictor | Above limit, returned DG1 | Undefined ratio, returned DG1 |
| --- | ---: | ---: | ---: |
| Input gate | 168 | 2 | 0 |
| Agreement gate | 65 | 103 | 2 |

For both Sod6 meshes a reference field had a norm at or below the denominator tolerance. The agreement gate selected DG1. The largest absolute difference between any route's final score and its selected direct component's score was zero. The direct CG1 score against the independently computed CG1 control was also zero. This is an internal consistency check. The rows include coarse and underresolved flow problems. No averages across unlike equations are taken.

A second [ready-to-run study](../../examples/benchmark-routes.json) uses the prepared advection predictor, 32 unstructured intervals with mesh seed 4501, five saved frames, speed 0.1 and six input seeds from 11 to 16. The illustrative RMS limit of 1 and relative gap limit of 0.1 returned the predictor in all six cases for both gates. The mean final relative gap from CG1 was 0.0176695 for DG1 and 0.0411783 for the predictor and both gates. Every one of the 24 fields was finite. Each route matched the corresponding direct result, score and weight identity. The choice of gate alone provides no improvement guarantee.

## Offline observations and missing cases

The browser fixture generated three periodic waves, sin(2πk(x − 0.1t)) for k = 1, 2, 3, at 129 abscissae including both endpoints and times 0, 0.45 and 1.3. A fourth requested sample was absent. The four methods were CG2, DG2, a prepared field operator and an input gate with limit 2 and DG2. All used 32 intervals and six saved frames between 0 and 2. Each eligible group used a single verified file snapshot. The comparison read the observations after completion.

At times 0.45 and 1.3, interpolation between adjacent saved fields used weights 0.125 and 0.25. An independent calculation evaluated each saved solution point by point, averaged incident traces at interfaces, interpolated in time and took the Euclidean error norm divided by √129. Across 24 comparisons, the largest absolute difference between this RMSE and the file report was 4.69 × 10⁻¹⁷ or less. The downloaded report retained all 16 outcomes per time including four failed entries. The job record and score CSV were byte-identical before and after the reads.

| At time 1.3 | Mean file RMSE | Maximum file RMSE | Common samples |
| --- | ---: | ---: | ---: |
| CG2 | 0.0293556 | 0.0557819 | 3/4 |
| DG2 | 0.0293792 | 0.0561516 | 3/4 |
| Field operator | 0.0311688 | 0.0581700 | 3/4 |
| Input gate | 0.0311688 | 0.0581700 | 3/4 |

An altered initial field was rejected before reading any target frame. Another intact sample in the same file remained accessible. The group mean is an equal-weight arithmetic mean over common cases. A separate regression assigned two participants two scores each over three cases, with only one case in common. Their full means were 3 and 2. Their matched means were 2 and 3. Such a reversal is why coverage and matched statistics are recorded separately from individual scores.

## Web and distribution checks

The browser ran the six suites against the extracted wheel on a disposable loopback service with its own model directory. Chromium exercised viewport widths 1440, 1280, 1024, 801, 741, 740, 640, 390, 360 and 320 pixels. A layout check represents one state at one tested width. Behavioral assertions also exercised the steps connecting these states.

| Suite | Layout checks | Selected behavior |
| --- | ---: | --- |
| Workspaces | 140 | Direct URLs and drafts, DG2 dataset, two checkpoints, round trips, both gates, regional NOEM, saved recipes, score plots, interleaved failures and editable mesh support |
| Operators | 150 | Custom training stack, live charts, pause, resume, evaluation, save, cleanup, transfer, prediction |
| Presets and file observations | 120 | All filenames, input projection, grouped measurements, missing samples, cancellation, downloads |
| Multiple methods | 90 | Matched fields and differences, model identification, partial results and history |
| Basics | 130 | Method grouping, convergence, degrees, applications and field export |
| FEM and zoom | 130 | Native fields, adaptive problems, transient views and linked input |
| **Total** | **760** | Six suites |

A separate test used 24 seeds from 11 through 34 and the periodic advection preset with speed 0.1, 16 intervals and five frames. It submitted CG1, the prepared field operator and both DG1 routes. All 96 results had a score. The input gate returned the predictor in 24 cases. The agreement gate returned the predictor once and DG1 in 23 cases. The final group was selected by keyboard and the SVG covered all inputs. Every individual NPZ and the scores CSV matched the ZIP member byte for byte. A fifth participant, a repeated seed and a 25th seed were each rejected. The batch and synthetic file checks each also ran at all ten widths.

The three offline field checks covered 515 fields and 10,115 probes. The largest scaled difference, |value − reference| / (1 + |reference|), was 4.31 × 10⁻¹⁵ or less. These checks compare the representation served to the viewer with direct numerical probes.

The source and extracted wheel each passed 1,217 pytest cases, including numerical errors, stale and incompatible models, duplicate variants, corrupted or incomplete datasets, cancellation and migration. Ruff and mypy reported no issues. The static import checks found no cycles across 86 Python modules or 17 JavaScript modules, including the deferred Operators import. The model and job preflights worked without importing the optional training, HDF5 and mesh-export frameworks.

A separate local service restored 20 existing simulation jobs, 40 fields and 12 comparisons, plus two persistent operator runs. All 113 saved responses passed the byte checks, all 110 files in the existing model directory passed their checksums and the browser reopened all 18 jobs with completed fields. Four new trial groups ran on the isolated port after that comparison. The live service received no test submissions.

## Reproduction

The checks used Linux, Python 3.14.8, NumPy 2.5.4, SciPy 1.18.1, PyTorch 2.14.1+cu132, h5py 3.16, Node 26.12 and headless Chromium 156. Commands below assume an existing project environment, a fresh scratch directory and compatible optional dependencies. Set `MODELS` to a disposable copy of the prepared library with all 85 default field models. Set `DATA` to a directory containing the synthetic advection training fixture and `CHROME_HEADLESS_SHELL` to the browser executable. Browser tests start real jobs and write data locally. Keep them separate from a working service.

```sh
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
OUT=$(mktemp -d)
ruff format --check . tools/ss-os
ruff check . tools/ss-os
python -B -m mypy
python -B -m pytest -q --tb=short
for f in src/scientific_solvers/workbench/static/*.js scripts/browser*.js scripts/check_fields.mjs
do
    node --check "$f"
done
python -B -m scientific_solvers operator examples/scheme-data.json --preview --models "$OUT/models"
python -B -m scientific_solvers study examples/benchmark-advection.json --output "$OUT/advection.zip"
python -B -m scientific_solvers study examples/benchmark-routes.json --models "$MODELS" --output "$OUT/routes.zip"
python -B examples/workspaces.py
python -B scripts/check_operator_lab.py --models "$MODELS" > "$OUT/lab.json"
python -B scripts/check_workspaces.py --models "$MODELS" --sweep --table "$OUT/pairs.csv" > "$OUT/checks.json"
python -B scripts/check_examples.py --probes | node scripts/check_fields.mjs
python -B scripts/check_examples.py --highest --probes | node scripts/check_fields.mjs
python -B scripts/check_examples.py --partial --probes | node scripts/check_fields.mjs
python -B scripts/refinement.py
python -B examples/finite_elements.py
python -B scripts/check_fem.py
python -Bu -m scientific_solvers serve --port 8893 --models "$MODELS" --data-dir "$DATA"
```

In a second terminal with the same environment and a free output folder, run the browser checks.

```sh
OUT=$(mktemp -d)
for mode in operators workspaces observe-training comparisons basics fem
do
    python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 \
        --output "$OUT/$mode" "--$mode"
done
```

The isolated validation helpers and exact commands for packaging, special fixtures and restoration are listed in the [handoff](../tasks/workspaces.md). A fresh calculation can change wall-clock times. A different device, dependency build or set of learned weights can change model results.

## Limits

Applications use the built-in scalar, coupled and flow models supported by the field predictor. The analytic Basics cases exercise classical methods. Regional NOEM works with its own element response. Input and agreement rules use whole-field models. Training on a custom grid with unequal counts requires an explicit change of grid. Comparison groups run at most four participants, with additional cases executed in sequence. The study service retains a bounded in-memory history. Save setups and numerical exports before shutting it down.

No external PDEBench solution download, sealed-label assessment, certified reliability measurement, client acceptance, remote computation or public distribution was part of these checks.
