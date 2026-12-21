# Command registry

The current toolbox and the earlier study have distinct commands and evidence. Run in an existing Python 3.14 environment from the repository root. In a full checkout, read the environment policy in `docs/development/environment.md` before any environment change. Inspect `git status --short` before editing. The [historical environment capture utility](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/capture_environment.py) belongs to that earlier revision. Keep exports private.

## Run the toolbox

When running the sources, set `PYTHONPATH` for this shell. An installed distribution exposes `scientific-solvers` and the same module entry point. The thread settings below reproduce the local checks. The package makes no global thread or backend changes.

```sh
export PYTHONPATH=src
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m scientific_solvers --version
python -B -m scientific_solvers list
python -B -m scientific_solvers list 1d_cfd
python -B -m scientific_solvers list --workspace schemes
python -B -m scientific_solvers list advection --workspace orchestrators
python -B -m scientific_solvers solve --help
python -B -m scientific_solvers serve
```

Open the [loopback workbench](http://127.0.0.1:8765/). Choose **EN** in the header to follow these commands in English. The adjacent button selects Simplified Chinese. See [language and search](workspaces.md#language-and-search) for defaults and persistence. Use **Open** for a setup JSON (up to 4 MB) or a saved field JSON (up to 64 MB within the interactive mesh and frame limits). The field viewer does not send the file to the server. **Back to setup** restores the prior study. For NPZ files, use `Solution.load(path)` in Python. Set `--port`, `--models` or `--data-dir` on `serve` as needed. The local service takes one job at a time. Stop jobs in the interface. Ctrl+C closes the server and removes its temporary result store. Download completed results before closing. Data and weights stay on the host.

| Task | Example |
| --- | --- |
| Continuous FEM on a specific preset | `python -B -m scientific_solvers solve 1d_cfd --preset Sod6.hdf5 --method cg --resolution 64` |
| Discontinuous FEM and output | `python -B -m scientific_solvers solve advection --profile sine --param beta=0.4 --mesh unstructured --resolution 64 --method dg --frames 11 --compare --output outputs/dg.npz --vtu outputs/dg.vtu` |
| A mesh from Python or the workbench | `python -B -m scientific_solvers solve darcy --mesh-file mesh.json --method dg` |
| Neural elements in selected coarse cells | `python -B -m scientific_solvers solve darcy --method noem --mesh unstructured --resolution 12 16 --elements 2 3 19 --compare` |
| All cells as neural elements | `python -B -m scientific_solvers solve 2d_reacdiff --method noem --resolution 8 --end 0.1` |
| Use one official input from a local file | `python -B -m scientific_solvers solve advection --input "$DATA/1D/Advection/Train/1D_Advection_Sols_beta0.1.hdf5" --sample 0 --method dg` |
| Import a simplex mesh | `python -B -m scientific_solvers solve darcy --mesh-file "$MESH" --method cg` |
| Generate independent training pairs and fit | `python -B -m scientific_solvers train burgers --samples 128 --model outputs/burgers.npz` |
| Inference with an explicit artifact | `python -B -m scientific_solvers solve burgers --method neural --model outputs/burgers.npz --compare` |
| Predict using a matching local artifact | `python -B -m scientific_solvers solve swe --mesh unstructured --method neural --resolution 24` |

For a finer transient HDF5 input, add `--project-input` to use [lumped P1 transfer](pdebench.md#transferring-fine-initial-data) in `solve`, `examples/observations.py`, `scripts/refinement.py --input` and `scripts/verify_presets.py`. The preset check requires `--data-dir` and an explicit list of transient filenames. The default uses point interpolation.

The command line rejects existing output and model destinations. Use a fresh path for each write. `--bounds` takes lower and upper endpoints per axis. `--dt` bounds transient FEM and NOEM time steps. `--max-steps` sets the integration budget. `--frames` sets evenly spaced observations. Darcy is steady. `--seed` controls generated initial conditions and `--mesh-seed` controls geometric perturbations. `--input` and `--preset` must agree for indexed filenames. See the [catalogue](pdebench.md) for precise conventions.

## Finite element library

The [library guide](finite-elements.md) maps methods to equations and explains the numerical choices. Use `list --basics` and `list --pdebench` to inspect the two equation libraries. Pass `list --methods FAMILY` to see solver groups, formulations and defaults. `solve` reports the sampled output range, algebraic diagnostics and, where available, final analytic errors. Each output file requires a new path.

```sh
python -B -m scientific_solvers list --basics
python -B -m scientific_solvers list --pdebench
python -B -m scientific_solvers list --methods advection_2d
python -B -m scientific_solvers list --methods darcy
python -B -m scientific_solvers solve advection_3d --method dg --degree 3 --resolution 3 --view field.json
python -B -m scientific_solvers solve burgers_1d --method cg --degree 4 --scheme galerkin
python -B -m scientific_solvers solve poisson_2d --method cg --degree 3 --assembly partial --refine 2 --fraction 0.5
python -B -m scientific_solvers solve poisson_2d --method dpg --degree 2 --enrichment 2 --resolution 4
python -B -m scientific_solvers solve maxwell_3d --method q_nd --degree 2 --resolution 2
python -B -m scientific_solvers solve heat_2d --method dg --degree 2 --penalty 6 --frames 9 --integrator radau
python -B examples/finite_elements.py
```

`--view` writes a self-contained field for **Open** in the workbench. Use `--output` for a numerical archive. `--refine` selects a residual-driven linear pilot on the chosen Poisson grid. Its final mesh goes to a simplex method. `--assembly partial` uses quadrature data with Jacobi preconditioning. It defaults to conjugate gradients. Select `--solver` to override a supported steady solver. `--degree` selects the trial degree convention from the library guide.

## Reproduce a study

Use **Save setup** in the workbench or one of the files below. The `study` command runs the same study engine without a web server. The first example compares four orders across four mesh levels. The second keeps the base grid and FEM settings, takes the physics from the named preset and uses generated inputs. Omit the optional filename after `--paired` to use the paired model's defaults. Always give a fresh ZIP destination.

```sh
python -B -m scientific_solvers study examples/advection-convergence.json --progress --output rates.zip
python -B -m scientific_solvers study examples/advection-convergence.json --paired 1D_Advection_Sols_beta0.1.hdf5 --output application.zip
python -B -m scientific_solvers study examples/advection-degrees.json --output degrees.zip
python -B -m scientific_solvers study examples/burgers-convergence.json --output burgers-rates.zip
```

The degree study holds the mesh fixed, solves for each selected degree and writes a table with degrees of freedom and L² errors. Applying `--paired` to such a study transfers the highest degree. Use `--paired` only for the three [paired examples](finite-elements.md#equation-libraries).

Pass `--data-dir` or `--models` to reproduce a setup using a local sample or frozen model. The JSON summary goes to standard output. Progress goes to standard error. Inspect `status` and `failures` for a partially successful group. A ZIP is retained when at least one solve finished.

## Four workspaces

The [workspace guide](workspaces.md) covers direct links, the method library and score interpretation. The following examples use a new output path and an isolated library. The first two are independent of the optional training framework. The last uses PyTorch and a separate temporary directory.

```sh
OUT=$(mktemp -d)
python -B -m scientific_solvers study examples/benchmark-advection.json --output "$OUT/transport.zip"
python -B -m scientific_solvers operator examples/scheme-data.json --preview --models "$OUT/models"
python -B examples/workspaces.py
```

Omit `--preview` to generate the named dataset in `$OUT/models`. Pass `--models "$OUT/models"` to `serve` to work with it. A second generation needs a different dataset name.

For a direct comparison with both routing strategies, supply a model directory with the default periodic advection weights at speed 0.1. This example needs no training framework or HDF5 file.

```sh
python -B -m scientific_solvers study examples/benchmark-routes.json --models "$MODELS" --output "$OUT/routes.zip"
```

Use `list --workspace benchmarks` or `list FAMILY --workspace operators` to discover method groups. Python `studies.workspace_methods(family)` and `GET /api/catalog` provide the same per-equation `workspaces` map. Mesh constraints, model availability and parameter limits are checked at configuration time.

The `study/1` format accepts `workspace`. Use `schemes` for classical methods, `orchestrators` for routes or NOEM, and `benchmarks` for a comparison protocol. Older unscoped files remain readable. Operators have their own `operator-plan/1` format. The [example](../examples/workspaces.py) constructs both request types.

| Study fields | Meaning |
| --- | --- |
| `routes` | One object per `input_gate` or `agreement_gate` with `limit`, optional `operator` SHA-256, `scheme` containing `method` and `options`, and `on_error` set to `stop` or `scheme`. Agreement may specify `component`. |
| `benchmark` | Choose `reference` from `analytic`, `cg` or `none`. Use `metric` equal to `relative_l2` or `l2`. Optional `component` and nonnegative `limit` select the field and target. |
| `seeds` or `samples` | Two to 24 distinct generated input seeds or local zero-based sample indices instead of a single sample, parameter sweep or convergence study. |
| `versions` | Use `operator` for `neural`, then map additional labels such as `neural~2` to distinct model fingerprints. Gate variants such as `input_gate~2` have their own entries in `routes`. Include the primary participant as well. |

All writes use the same JSON headers as the simulation example below. The server resolves weights in its own model directory. The following paths are relative to `/api`.

| Endpoint | Effect |
| --- | --- |
| `GET /library` or `GET /library/{sha256}` | List saved schemes and strategies or retrieve a verified complete recipe. |
| `POST /library` | Supply `name` and `setup` to save one scheme or composition. A strategy pins the resolved weights. |
| `POST /library/{sha256}/apply` | Supply a benchmark setup. Receive a combined setup after checking physics, method, region and mesh. |
| `POST /library/{sha256}/remove` | Send `{}` to remove this recipe only. |
| `GET /jobs/{id}/scores.csv` | Retrieve per-case rows for a finished benchmark, including missing and failed measurements. |
| `POST /jobs/{id}/cases/{case}/observations` | Supply `{"frame":-1}` for the last stored frame. After a benchmark, verify one original file input and measure its completed participants against one shared snapshot. Case indices start at zero. |
| `POST /jobs/{id}/results/{slot}/observation` | Request an offline file observation for a completed eligible participant. Use `{"frame":-1}` for the final stored frame. |

## Multi-method workbench

In **Schemes**, open **Method → Compare methods**. Select two to four methods or orders, configure the mesh, and press **Run comparison**. See [field and metric conventions](pdebench.md#comparing-methods). To exercise the same API with a small two-method study on an idle local service, use the commands below. The preview creates no run. The job request starts a simulation.

```sh
base=http://127.0.0.1:8765/api
study='{"problem":{"family":"burgers","end":0.04},"mesh":{"kind":"unstructured","resolution":24},"methods":["cg","dg"],"frames":5}'
curl -fsS -H 'Content-Type: application/json' -H 'X-Workbench: 1' -d "$study" "$base/preview"
job=$(curl -fsS -H 'Content-Type: application/json' -H 'X-Workbench: 1' -d "$study" "$base/jobs" | python -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -fsS "$base/jobs/$job"
```

After completion, use the following requests to retrieve the comparison mesh, times, fields and final scalar values. Indices start at zero.

```sh
curl -fsS "$base/jobs/$job/cases/0/comparison"
curl -fsS "$base/jobs/$job/cases/0/comparison/4/0"
```

`POST /api/paired` returns a corresponding study with the target problem's defaults and the original FEM and base mesh settings. Send the original study as JSON with the same headers as for preview. Add `?reference=1` to the comparison metadata, comparison frame or result JSON URL to request analytic reference data where available. A known profile yields reference coefficients for offline viewing and the comparison frame includes quadrature errors. An ordinary PDEBench view never loads test labels.

Use `methods` for a group or `method` for a single solve. The group accepts two to four compatible IDs in any order. All PDEBench families support `cg`, `dg`, `neural` and `noem`. Advection and Darcy add specialized formulations. `GET /api/catalog` gives per-equation `methods` and `fem` settings for both catalogues. The [example study](finite-elements.md#study-settings) illustrates the optional `fem` and `adapt` keys. Use `POST /api/jobs` for scoped simulations. Older unscoped clients can use `POST /api/compare` for one PDEBench solve with a CG control or `POST /api/train` to prepare default weights per case. `POST /api/jobs/{id}/cancel` with `{}` stops the job. `GET /api/jobs/{id}/results.zip` provides setup, summary and all saved NPZ files. `results[i].completed` is the output slot to use with `GET /api/jobs/{id}/results/{slot}.json`. Slots can have gaps after failure or cancellation.

## Operator experiments

Open [Operators](http://127.0.0.1:8765/#operators) or use `operator` with a plan JSON. See the [operator guide](operators.md) for setup, iteration, diagnostic definitions and data roles. Experiments and saved models persist below the selected models directory. The wheel includes the interface. The source distribution also contains the plans, examples and verification scripts.

```sh
python -B -m scientific_solvers operator --help
python -B -m scientific_solvers operator examples/operator-advection.json --preview
python -B -m scientific_solvers operator examples/operator-advection.json --output outputs/operator-trial.zip
python -B -m scientific_solvers operator --list
```

`--preview` normalizes weights, data identifiers and resource estimates without starting a job. A run writes a JSON summary to standard output. Keep the 32-character `id` to resume an interruption. `--output` needs an unused ZIP name. With `ID` set to an interrupted record or `WEIGHTS` set to a trusted operator NPZ, use the relevant command below. Select the same model and data directories as the server when sharing local records. Avoid concurrent writers to a trial.

```sh
python -B -m scientific_solvers operator --resume "$ID"
python -B -m scientific_solvers operator --import-model "$WEIGHTS"
python -B scripts/check_operator_lab.py
python -B scripts/check_operator_lab.py --models .local/scientific-solvers/models
```

The [bounded check](../scripts/check_operator_lab.py) trains small mixed networks for all eleven PDEBench families, evaluates on a different mesh and compares four architectures on the same advection development inputs. Passing `--models` also checks each default field model. Add `--device cuda` for the fitting steps on a compatible GPU. See the [measured example](reports/operators.md).

The local HTTP interface uses the same origin and `X-Workbench: 1` for writes. POST bodies use JSON except for the numeric NPZ import. All paths below are relative to `/api/operators`.

| Endpoint | Effect |
| --- | --- |
| `GET /api/operators` | The root endpoint lists model identities, local datasets, block and metric choices and training availability. |
| `POST /device` with `{}` | Probe the optional training framework and CUDA in a separate process. |
| `POST /preview`, `POST /runs` | Validate a plan, then submit that plan for `generate`, `train`, `validate`, `infer` or `finalize`. |
| `GET /runs`, `GET /runs/{id}` | Inspect summaries or one full run with curves and reports. |
| `POST /runs/{id}/pause`, `/cancel` or `/resume` | Send `{}`. Pause applies to training. Retry a stopped job with its original request. |
| `POST /runs/{id}/cleanup` | Preview with `{"apply":false}`. Confirm with `{"apply":true}` for this run only. |
| `GET /runs/{id}/best.npz` or `latest.npz` | Retrieve available weights from a stopped training trial. |
| `GET /runs/{id}/results.zip` or `metrics.csv` | Download retained evidence. |
| `GET /runs/{id}/fields/{i}.json`, `.npz` or `.csv` | Inspect a zero-based prediction from inference or development. JSON includes available references. |
| `POST /template` | Submit an inference plan with `query.kind=problem` to receive input arrays and mesh order. |
| `POST /reuse` | Supply `target` with `trial`, `checkpoint` (`best` or `latest`) and `fingerprint`. Keep the selected numeric weights independently of trial cleanup. |
| `POST /import` | Send one Scientific Solvers weight file as `application/octet-stream` up to 48 MiB. |
| `GET /models/{fingerprint}.npz` or `.json` | Retrieve a finalized version or its model card. |

## Parameterized response examples

From a checkout or unpacked source distribution with the settings above, use the [three-family guide](response.md). The first command needs no learned checkpoint. For the second, set `FIT` to the directory of selected JSON weights from the local demonstration package. Use a fresh output filename.

```sh
python -B -m examples.parameterized
python -B -m examples.parameterized --fit "$FIT" --save fields.npz
python -B -m pytest -q tests/test_response.py tests/test_transport_bounds.py
```

In a full checkout, see `research/response/README.md` for the separate historical partition adapter, independent integration, calibration, stress tests, local replay, tables and checks. The research runs use their own import paths, control artifacts and a fresh output directory. Their solver and reference data are outside the installed package.

## Operator preparation and verification

Training requires the optional PyTorch dependency. Frozen prediction and NOEM work on CPU with NumPy and SciPy. A directory can contain one default field model per distinct physics key and multiple explicitly selected operator versions. A matching existing model is checked and reused. Use new `--models` and `--cache` directories to prepare an independent collection. A base installation does not include fitted weights or training data.

By default, `scripts/prepare_models.py` writes model files to `.local/scientific-solvers/models` and generated input and output blocks to `.local/scientific-solvers/training`. A saved block records the CG recipe, mesh fingerprint, problem signature, batch identity and SHA-256 digest. Reuse verifies metadata, shapes and content. Use a fresh cache when these change. Each completed artifact is linked into place on the same local filesystem without replacing a pre-existing file. This requires local hard-link support. Temporary files are cleaned up on normal exit. See the [cache consistency check](reports/pdebench.md#training-cache-consistency).

```sh
python -B scripts/prepare_models.py --help
python -B scripts/prepare_models.py --all-presets --workers 3 --device cuda
python -B scripts/prepare_models.py --families swe ns_incom --workers 3 --device cuda
python -B scripts/verify_presets.py --workers 5
python -B scripts/verify_presets.py --workers 5 --defaults
python -B scripts/verify_operators.py
python -B scripts/verify_operators.py --all-presets --workers 3
python -B scripts/refinement.py
python -B scripts/refinement.py --gas
python -B scripts/refinement.py --vortex
python -B scripts/check_dynamics.py
python -B scripts/check_dynamics.py --dam
python -B scripts/check_dynamics.py --stability
python -B scripts/check_shocks.py
python -B scripts/compare_assembly.py
```

The independent operator check compares predictions and CG controls for the eleven defaults. Use `--all-presets` for all 85 physics keys. That command reuses frozen models, builds a new control for each mesh and generated input, and reports absolute and relative errors. Worker progress goes to standard error. Redirect standard output to a JSON file for analysis.

The [three-dimensional vortex check](reports/pdebench.md#a-three-dimensional-vortex-with-variable-density) runs 24 pairs of simulations with different time steps. The largest uses 24 intervals per direction. It reads no data or model.

The [shock check](reports/pdebench.md#shock-and-contact-profiles) evaluates the seven Sod profiles against their inviscid limits. Use `--method cg dg noem` to run the three assembled methods without saved models. Each line contains one mesh, method, resolution and final set of errors.

The optional Linux [timing check](reports/pdebench.md#larger-flow-operators) uses separate processes for eight generated flow problems. Run `scripts/compare_assembly.py` with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. Redirect its standard output to a new JSONL file to retain all timings and peak memory readings.

Without `--all-presets` the preparation command fits the eleven defaults. Add `--families` to limit either mode to one or more families. The second preparation example checks and reuses the two water and incompressible flow defaults when the full collection is already present. CPU training is available with `--device cpu`. The all-preset command generates tens of thousands of FEM training examples. The preset verification command emits one JSON line per run. Its default matrix checks all 375 files on small development grids. The `--defaults` switch selects one preset for each of the 85 physical configurations with the normal workbench grid, seed zero, all NOEM cells and the usual observation count. It requires the complete model set for all four methods. To check a subset, use `--files Sod6.hdf5 --mesh unstructured --method cg dg noem`. With `--data-dir "$DATA"`, name the exact local files with `--files`. Use `--fraction 0.002` for a short FEM and NOEM check. Neural inference always keeps the fitted horizon.

The following offline comparison requires a matching local model and an authorized training file. It solves four forward problems from sample zero before reading the specified observation. Omit `--frame` for the last stored field. An axis can have an extra timestamp beyond it. The CLI `--observe` switch works on a single solve and can also take a frame index. Both interfaces report differences only after prediction. Time interpolation applies only to saved predictions. The `archive_errors` object contains RMSE on the file coordinates and `errors` contains the spatial L² differences on the solver mesh. The `--max-steps` budget also applies independently to the optional CG control. If a valid prediction has an unavailable control, `cg_control_unavailable` records why and the requested output is still saved.

```sh
python -B -m scientific_solvers solve advection --input "$DATA/1D/Advection/Train/1D_Advection_Sols_beta0.1.hdf5" --method dg --observe
python -B examples/observations.py "$DATA/1D/Advection/Train/1D_Advection_Sols_beta0.1.hdf5" --frame 200
```

For the independent scalar and Darcy conditions, supply local copies of the 21 corresponding training files under `$DATA`, either flat or in the official directory tree. These checks report descriptive evidence and require no model. The refinement commands cover four files and five continuous P1 sequences, including a repeat with projected initial data. The final 2D and 3D resolutions can each take tens of minutes on a laptop. Use the same single-thread settings as for the timing check.

```sh
python -B scripts/check_observations.py --data-dir "$DATA"
python -B scripts/refinement.py --input "$DATA/1D/ReactionDiffusion/Train/ReacDiff_Nu0.5_Rho1.0.hdf5" --resolution 48 96 192 384 768
python -B scripts/refinement.py --input "$DATA/2D/DarcyFlow/2D_DarcyFlow_beta0.01_Train.hdf5" --resolution 8 16 32 64 128
python -B scripts/refinement.py --input "$DATA/2D/CFD/2D_Train_Rand/2D_CFD_Rand_M0.1_Eta0.01_Zeta0.01_periodic_128_Train.hdf5" --resolution 8 16 32 64 128
python -B scripts/refinement.py --input "$DATA/3D/Train/3D_CFD_Rand_M1.0_Eta1e-08_Zeta1e-08_periodic_Train.hdf5" --resolution 4 8 12 16 24 32
python -B scripts/refinement.py --input "$DATA/3D/Train/3D_CFD_Rand_M1.0_Eta1e-08_Zeta1e-08_periodic_Train.hdf5" --resolution 4 8 12 16 24 32 --project-input
```

Specialized NOEM examples use `python -B examples/noem.py` and `python -B examples/perforated.py --rows 3 --html outputs/plate.html --vtk outputs/plate.vtk`. Use a new destination in an existing directory. See the [motif guide](architecture/noem.md).

## Development checks

The checks for `tools`, `scripts/check_context.py` and Git history require the full repository. In a source distribution, run the toolbox tests with `python -B -m pytest -q`.

```sh
ruff format --check . tools/ss-os
ruff check . tools/ss-os
python -B -m mypy
python -B -m pytest -q
python -B -m unittest discover -s tools -v
python -B scripts/check_context.py
git diff --check
```

For an installed distribution, omit `PYTHONPATH=src` and use `python -B -m pytest -o pythonpath=. -q`. Optional tests report skips when their dependencies are absent. Tests in `tools` check the separate study OS. With an available Hatchling builder, `python -IB -m hatchling build` builds a wheel and source distribution without dependency resolution. The [verification record](reports/basics.md) describes the actual builder and package checks.

Additional finite element checks use the same local CPU environment. `check_examples.py` writes one JSON record per configuration and checks saved native fields. `check_bases.py` is an optional comparison with an existing Basix installation. Basix is independent of the runtime package.

```sh
python -B scripts/check_fem.py
python -B scripts/check_examples.py
python -B scripts/check_examples.py --highest
python -B scripts/check_examples.py --partial
python -B scripts/check_bases.py
python -B scripts/check_basics.py
python -B scripts/check_basics.py --transport
python -B scripts/check_basics.py --applications
python -B scripts/check_basics.py --degrees
python -B scripts/measure_basics.py --repeats 5
```

To check offline interpolation and analytic references against Python at the same physical points, run the following in a shell with Node.js. The pipeline uses the workbench evaluation code.

```sh
set -o pipefail
python -B scripts/check_examples.py --probes | node scripts/check_fields.mjs
python -B scripts/check_examples.py --highest --probes | node scripts/check_fields.mjs
python -B scripts/check_examples.py --partial --probes | node scripts/check_fields.mjs
```

To check the local translations against the actual scientific catalogue with a recent Node.js runtime, run the following from the checkout.

```sh
python -B -c "import json; from scientific_solvers.studies import catalog; print(json.dumps(catalog(None)))" | node scripts/check_language.mjs
```

For Linux browser checks, start a workbench at port 8893. In a second shell run the following command with an existing Chromium headless shell and Bubblewrap. The browser test submits small jobs, may fit the shallow-water model if missing, and writes screenshots in the chosen directory. Add `--observe-training` only with an advection β = 0.1 training file or matching synthetic fixture in the server's data directory. This option exercises single and grouped offline comparisons, sample failures, unmatched frames, cancellation and separate JSON and CSV exports.

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --output .local/browser-check
```

Use `--language` to check single-language labels, the previous display preference, saved and storage-restricted settings, accessible names, input method composition, draft preservation and dataset guide. Add `--english` to a normal workflow check to run it with the saved English preference. For legible screenshots on a host without a system CJK font, add `--font "$CJK_FONT"` pointing to an existing local TTF, OTF or TTC file. The optional read-only mount is confined to the test browser.

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --language --output .local/display-check
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --english --basics --output .local/english-check
```

To exercise cross-workspace transfers, direct URLs, saved recipes, both gates, NOEM and benchmark scoring, use an isolated service with the training dependency available. The browser creates persistent trials, weights, a dataset and recipes in the service's models directory. The numerical script needs a local copy of all 85 default weight files. Set `MODELS` to that directory. Omit `--sweep` to skip the additional 340 comparisons. With `--sweep`, add `--table path/to/new.csv` for one row per pair of comparisons. Existing output paths are rejected.

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --workspaces --output .local/workspace-check
python -B scripts/check_workspaces.py --models "$MODELS" --sweep
```

To exercise the five operator stages on a disposable server with PyTorch, use the following command. It creates temporary trials and one saved version in that server's models directory. It tests pause, resume, custom inputs, error limits, matching assessments, field views, trial cleanup, NPZ import and transfer back to a simulation. No pre-existing weights are required.

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --operators --output .local/operator-check
```

For the synchronized comparison flows, start a disposable service with all 85 local model files. The `--comparisons` check covers model readiness, group cancellation, partial failure, saved setups, history, field inspection and export. Use `--fem` for native fields, adaptive meshes, auxiliary fields, linked zoom and mouse and touch input. Use `--basics` for the grouped catalogue, repeated degrees, convergence, paired applications, analytic errors, high-order export and reopening. The final command starts a separate temporary loopback service for four-method numerical checks. Omit `--files` to cover every preset. Use `--serial` to run the same cases individually in a selected installation. Both modes emit one JSON record per case and mesh.

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --comparisons --output .local/method-check
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --fem --output .local/fem-check
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --basics --output .local/basics-check
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -B scripts/check_methods.py --mesh structured unstructured --files Sod6.hdf5
```

See the [comparison verification record](reports/pdebench-comparison.md) for reproduction with the previous wheel.

## Development OS

From the repository root, use the existing Python 3.14 interpreter. The operating guide at `docs/OS.md` in a full checkout lists lifecycle flags, side effects, evidence requirements and exit codes. The study commands require that checkout and its Git history.

| Purpose | Command | Effect |
|---|---|---|
| Validate the S series | `tools/ss-os validate` | Read-only graph, journal, evidence and generated view checks |
| Inspect eligible work | `tools/ss-os next` | Read-only priority order |
| Accept an internally reviewed task | `tools/ss-os accept S01 --subject "$reviewed_subject" --review "$review_file" --by codex --delegated` | Substitute the current card and exact reviewed submission. Record the delegated decision under `docs/development/workflow.md` and print next work. |
| Inspect a task | `tools/ss-os context build S01` | Read-only brief with reference digests |
| Inspect blockers | `tools/ss-os context blockers S01` | Read-only explanation |
| Inspect history | `tools/ss-os history S01` | Read-only event history |
| Inspect progress | `tools/ss-os status` | Read-only dashboard |
| Update generated documentation | `tools/ss-os status --write` | Rebuilds docs/STATUS.md and docs/tasks/solo-work.md |
| Check an internal stage | `tools/ss-os cover G1` | Exit 1 while incomplete. Also supports G2 and G3. |
| Check shared identities | `tools/ss-os overlap` | Exit 1 for pending or mismatching interfaces |
| Exercise OS fixtures | `python3 -B -m unittest discover -s tools -v` | Temporary test workspaces only |
| Format check | `ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py` | Tooling outside package defaults |
| Lint | `ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py` | Tooling outside package defaults |
| Type check | `python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py` | Separate tooling type check |
