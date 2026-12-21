# Method comparisons in Scientific Solvers 0.3.0.dev1

Codex ran these engineering checks on 16 December 2026 in the existing Linux CPU environment. The [plan and handoff](../tasks/method-comparison.md) cover the workbench request. The [previous numerical report](pdebench.md) documents solver accuracy and known limitations. The checks here address concurrent execution, field alignment, storage and interaction. All job accuracy statuses remain unverified.

## Reading the chart

The following figure came from **Save figure** in the English workbench. Choose **Burgers**, keep the default physics, select **Compare methods → Select all** and choose **Left half** in **Solver setup**. The common base mesh has 48 intervals. NOEM uses 24 selected intervals. All methods save 11 frames.

![Burgers velocity on the final frame with the four selected methods on one axis](pdebench-burgers.png)

When curves almost coincide, choose **Differences**. The next export uses discontinuous FEM as the baseline at the same time. Positive values mean that the displayed method gave a higher value. A small gap alone cannot identify the more accurate solution.

![Three pointwise differences from discontinuous FEM at the final time](pdebench-burgers-difference.png)

For 2D fields, the [Darcy example](pdebench-comparison.png) shows all four methods at the third sweep value, β = 10. The shared scale, common point and individual values allow a direct spatial comparison. See the [guide](../pdebench.md#comparing-methods) for sections, time controls and downloads.

## Matched numerical checks

| Check | Cases | Outcome |
| --- | ---: | --- |
| Catalogue configurations with all methods and default grids | 375 | Every setup passed validation. |
| Grouped jobs on structured simplices | 375 | 1,500 saved fields matched individual execution. |
| Grouped jobs on unstructured simplices | 375 | 1,500 saved fields matched individual execution. |
| Additional method combinations on imported meshes | 44 | All 11 choices of two or more methods succeeded in each of four problems. |
| Maximum workbench sweep | 24 | All 96 result slots and both ends of the ZIP index were checked. |

The catalogue run used generated inputs for every pinned filename across 11 families. The seed was 10001 plus the zero-based inventory position. Meshes had 24, 6 or 4 intervals per axis in one, two or three dimensions. Every third coarse cell starting at zero used NOEM. The remaining cells used the continuous approximation in that run. Each transient solution saved five frames. Steady Darcy saved one. All 85 existing physics keys used the same frozen weights as the previous wheel.

For each of 750 groups a loopback service started a child process with four methods, checked progress, then read the result metadata and the final first component through the chart API. An independent calculation from the preserved 0.3.0.dev0 wheel ran each method separately. The test matched the mesh fingerprint, SHA-256 of every field array and time array, step count and field range for all 3,000 pairs. No discrepancies were found. The SHA-256 of the byte-sorted 750 JSON lines was `1bdb93218cb347c725220da7506449bb4eb8f4d8e8cddffa80667c869724b17d` for both runs.

For the displayed scalar, a separate degree-two simplex quadrature checked 3,000 norms on native meshes and 12,000 entries of the full distance matrices on the common partition. Absolute and relative tolerances were both `1e-12`. Manufactured discontinuous fields and affine solutions on both mesh types in dimensions one to three independently checked prolongation at the refined vertices. The tests reject incompatible times, source identity, region order and coarse mesh. See the [alignment rule](../architecture/overview.md#multiple-methods-in-one-study).

The 44 additional HTTP jobs used explicit unstructured connectivity with seed 3. Advection, diffusion–reaction, steady Darcy and 3D gas flow used respectively 11, 4, 4 and 3 intervals per axis, input seed 759 and three transient frames. Method order followed subsets of `noem, neural, dg, cg`. NOEM used cells `[last, 0, 2]`. Every available component and each method's field digest were checked across combinations. The separate maximum sweep used short advection runs with tiny disposable training fixtures. Neither check estimates predictive quality.

## Reproduction

Use the repository's existing Python 3.14 environment and the same frozen local operator files. The test used Python 3.14.8, NumPy 2.5.4 and SciPy 1.18.1 with single-thread numerical libraries. It split the previous-wheel runs across four processes and the grouped runs across two services, one per mesh type. The following lower-concurrency form uses the same queries and record format. Use a new directory for the results.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
work=$(mktemp -d)
python -B -m zipfile -e dist/scientific_solvers-0.3.0.dev0-py3-none-any.whl "$work/previous"
PYTHONPATH="$work/previous" python -B scripts/check_methods.py --serial > "$work/previous.jsonl"
PYTHONPATH=src python -B scripts/check_methods.py > "$work/grouped.jsonl"
LC_ALL=C sort "$work/previous.jsonl" > "$work/previous.sorted"
LC_ALL=C sort "$work/grouped.jsonl" > "$work/grouped.sorted"
wc -l "$work/"*.sorted
cmp "$work/previous.sorted" "$work/grouped.sorted"
sha256sum "$work/"*.sorted
```

The digest is specific to the environment, model files and record format. For a short run, add `--files Sod6.hdf5` to each driver invocation. This experiment reads no official held-out solutions. The [commands](../COMMANDS.md#development-checks) describe the software checks.

## Interaction and failure paths

Chromium headless shell 156.0.8078.4 exercised the public DOM with ten viewport sizes from 320 to 1440 pixels. The comparison path passed 90 layout checks across method selection, setup, review, 1D curves, 2D maps, 3D sections and their difference views. The original flow passed 110 checks and enumerated 375 preset names. The local observation check used a synthetic HDF5 training fixture. No official benchmark score follows.

The comparison flow checked seven PNG and CSV exports, an exactly zero baseline, the group ZIP, sweep values in the CSV, model requirements, frame playback, rapid field changes, a pinned probe across unequal panels and resizing, per-method inspection, history, setup reload, sparse results and interruption. A separate disposable server fitted a missing Burgers operator from 48 independent samples on CPU and completed the four selected methods without changing the existing model directory.

A synchronization barrier required three distinct execution threads to reach the solver with one input and mesh. An injected failure left both other files intact. Other tests stopped a long transient after the neural result was saved and recovered its original nonzero slot. They also compared a common synthetic HDF5 input across three methods, verified that a later change invalidated a requested observation, and recovered the existing chart without a new observation read.

A private Chromium check replaced only the scalar chart data with known affine fields, including a cell-dependent DG offset. It retained the solver's actual mesh and page lifecycle. The test switched between fields and signed differences on 1D, 2D and three 3D orientations at viewport widths 390, 640 and 1440. All 90 marker positions were within two display pixels and 321 point values agreed to within `1.5e-4 + 5e-5 |v|` after rounding the displayed coordinates and values. The test measures rendering and probing only. Its initial harness detached a live preview and triggered an observer error. The rerun above kept the normal page lifecycle.

One browser run against an intermediate wheel timed out on a preview after a large break in recorded wall time. Both local previews responded on inspection. The complete rerun passed, including all seven exports. No reproducible cause was established. A separate review reproduced a navigation defect after clearing the NOEM region and going back. The corrected flow allows editing the empty selection while disabling run and save. This path is now covered in `scripts/browser.js`.

## Distribution and verification commands

The local Hatchling 1.32.4 builder ran without dependency resolution. The wheel contains 49 package files including nine web assets. The source distribution includes tests, examples, comparison scripts, the guide and verification material. Neither distribution includes weights, data files or job history. Existing operators belong to a separate private offline archive. The five existing jobs were restored using a private local snapshot. All five NPZ and JSON downloads matched the earlier service byte for byte. Windows and WSL both returned HTTP 200 on the loopback home page.

```sh
ruff format --check . tools/ss-os
ruff check . tools/ss-os
python -B -m mypy
python -B -m pytest -q
python -B -m unittest discover -s tools -v
tools/ss-os validate
tools/ss-os next
python -B scripts/check_context.py
git diff --check
for f in src/scientific_solvers/workbench/static/*.js scripts/browser.js
do
  node --check "$f"
done
builder=.local/t008-reconstruction-01/env/bin/python
out=.local/method-comparison-01/build
"$builder" -IB -m hatchling build -t wheel -d "$out"
"$builder" -IB -m hatchling build -t sdist -d "$out"
```

For the isolated wheel check, extract the wheel into an otherwise empty directory, set `PYTHONPATH` to that absolute directory and run `python -B -m pytest -q -o pythonpath=.` in the checkout or extracted source archive. The browser checks used the [two development commands](../COMMANDS.md#development-checks) on port 8893 with `--comparisons` and `--observe-training` in separate sessions. A distribution replay covered the first filename of every family plus `Sod6.hdf5` on both mesh types. The 96 fields matched the previous wheel and full inventory.

## Limits

The workbench serves one local user and one active job. Concurrent methods share CPU, memory and storage. Recorded durations overlap and do not establish a speedup. Comparison requires the same coarse grid, problem, sample, time grid and compatible NOEM refinement. The group view uses spatial norms at the selected time. The existing single-method CG control can use a different mesh and integrates over saved times. The browser evidence covers Chromium on Linux. Other browser engines and standalone platforms were not tested.

## Internal engineering review

Subject: 681382262509982da39e6ed066967bddb35f14c3f17e10b91a085d8ceac18b00

Codex performed implementation and a separate self-review on 16 December 2026 in Asia/Shanghai under the owner's standing delegation. The subject identifies the working tree above Git revision `6714fa8`. It is the SHA-256 digest of `.local/method-comparison-01/subject.sha256`, a sorted, LF-terminated list of 103 product, test, build, workflow, documentation and example file digests. The review report and task handoff are outside that list.

1. **Study contract.** Reviewed `workbench/config.py` and the setup controls. Ordered selection, exclusive keys, case counts, saved times, model readiness, NOEM cell selection and per-method viewer limits passed their checks. Existing single-method studies retain the separate CG control.
2. **Execution.** Reviewed `worker.py`, `jobs.py` and the HTTP routes against the barrier, cancellation, failure, HDF5 and 96-slot tests. A group shares one input. Each file becomes available after saving. Sparse result IDs and archive names remain tied to the intended method. The chart reads saved results without observations or training.
3. **Numerics.** Reviewed `comparison.py`, `mesh.py` and `numerical/condensation.py` against the independent quadrature, manufactured traces, matrix and distribution replay. Shared refinement preserves each local affine function. A zero baseline yields no relative value. No accuracy or isolated performance claim follows.
4. **Interaction.** Returned the first review for the empty-region navigation correction. The revised subject changed `static/app.js` and the accompanying browser test. The regression and both final wheel flows passed. All seven PNG exports matched their source counterparts byte for byte. A read-only session on port 8765 exercised the four-method selection and opened an earlier DG result from history without submitting a job.
5. **Delivery.** The checkout and extracted wheel passed 324 tests each. The 15 separate OS tests, structural validation, Ruff, mypy, JavaScript syntax, relative links and Git whitespace checks passed. The previous study remains blocked at S25. No sealed input, external publication, client approval or historical study credit is involved.

Verdict: accept
