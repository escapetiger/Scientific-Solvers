# Finite elements and solution views in Scientific Solvers 0.4.0.dev0

Codex ran these engineering checks on 16 December 2026 in Asia/Shanghai. The [development plan](../tasks/fem-zoom.md) and [library guide](../finite-elements.md) define the scope. The six spaces in the [MFEM feature list](https://mfem.org/features/) and nine techniques in the [MFEM examples selector](https://mfem.org/examples/) guided the coverage. These are independent implementations. The checks below use analytic data, independent basis tabulations and matched toolbox calculations. They establish no equivalence to a particular MFEM build.

## Reproducing the numerical checks

Run in the existing Python 3.14 environment from the project root. Local versions were Python 3.14.8, NumPy 2.5.4, SciPy 1.18.1, h5py 3.16.0, meshio 5.3.5, pytest 9.1.1 and, for the optional basis comparison only, Basix 0.11.0. No package installation was needed.

```sh
export PYTHONPATH=src
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B examples/finite_elements.py
python -B scripts/check_bases.py
python -B scripts/check_fem.py
python -B scripts/check_examples.py
python -B scripts/check_examples.py --highest
python -B scripts/check_examples.py --partial
python -B scripts/refinement.py
```

The [basis check](../../scripts/check_bases.py) fits a change of basis to an independent tabulation and checks physical values and derivatives at other points. Across 88 local polynomial spaces the largest relative defects were 3.14 × 10⁻¹⁴ in value and 5.38 × 10⁻¹⁴ in derivative, rounded up. Separate tests check the assembly of shared degrees of freedom under permutations, the de Rham operators, Green and Stokes identities, discontinuous traces and periodic seams.

The [tutorial](../../examples/finite_elements.py) recovered a polynomial with mixed boundary conditions to L² error 1.30 × 10⁻¹⁵ or less. Mixed Darcy and hybridization used 600 and 192 global unknowns respectively with net outward flux 1. A rational quarter annulus with radii 1 and 2 gave area 2.356194490192. Knot insertion preserved the geometry. Two marking steps on a sine problem reduced the Galerkin error from 0.247351 on 8 triangles to 0.065208 on 49. DPG went from 0.255137 on 8 to 0.076954 on 32. The two estimators have different scales.

### Convergence

All 33 series in [check_fem.py](../../scripts/check_fem.py) met the two rate thresholds, residual and size checks for their respective problems. Selected spatial L² errors are below. The Poisson solution is sin(πx) sin(πy) with unit conductivity and source amplitude 2π². Here n counts intervals per axis. The first three columns of errors use n = 4, 8 and 16. The reported rate is log₂ of the last error ratio. The largest steady free-row residual over the series was below 7 × 10⁻¹³.

| Problem and method | Degree | n = 4 | n = 8 | n = 16 | Last rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Poisson H¹ | 2 | 4.3266e-3 | 5.4805e-4 | 6.8739e-5 | 3.00 |
| Poisson condensed | 3 | 3.3616e-4 | 1.9996e-5 | 1.2159e-6 | 4.04 |
| Poisson SIPG | 2 | 3.1871e-3 | 4.0290e-4 | 5.0759e-5 | 2.99 |
| Poisson mixed and hybrid pressure | 2 | 1.9506e-2 | 4.9516e-3 | 1.2427e-3 | 1.99 |
| Poisson HDG | 2 | 2.7428e-3 | 3.4504e-4 | 4.3170e-5 | 3.00 |
| Poisson primal DPG | 2 | 4.3641e-3 | 5.4942e-4 | 6.8784e-5 | 3.00 |
| Poisson spline | 2 | 2.3134e-3 | 2.5682e-4 | 3.1110e-5 | 3.05 |
| Maxwell on triangles | 2 | 2.0819e-2 | 5.2170e-3 | 1.3052e-3 | 2.00 |
| Grad-div on triangles | 2 | 1.1939e-2 | 3.0475e-3 | 7.6607e-4 | 1.99 |
| DG elasticity on boxes | 2 | 1.0155e-2 | 1.3222e-3 | 1.6746e-4 | 2.98 |
| Heat H¹ | 2 | 2.6836e-3 | 3.3619e-4 | 4.2019e-5 | 3.00 |
| Wave displacement SIPG | 2 | 2.4934e-3 | 2.3638e-4 | 2.4053e-5 | 3.30 |

Heat and wave used final time 0.25, five frames and a time step bound 0.25/n². Time and mesh errors both change. The periodic advection checks used n = 12, 24 and 48 with the same P1 sampled initial condition for all four library methods. Their last rates rounded to 2.00. The absolute integral drift stayed below 10⁻¹¹. These are observations on smooth examples. They do not predict the error on a particular user mesh or under a material jump.

### Study matrix

[check_examples.py](../../scripts/check_examples.py) enumerates valid problem, method and mesh choices in the live catalogue. It exercises configuration, preview, computation, save, reload, coefficient equality and JSON generation. Each full pass covers 21 methods and 17 families, including Darcy and periodic advection. Analytic errors are available on 139 of the 171 combinations. The other 32 keep their reference error unknown.

| Pass | Configurations | Largest spatial DOF count | Largest reported steady residual |
| --- | ---: | ---: | ---: |
| Workbench defaults | 171 | 5,472 | 9.20e-13 |
| Highest advertised degree with two intervals per axis | 171 | 6,300 | 1.39e-13 |
| Partial assembly on supported default meshes | 29 | 1,089 | 9.90e-11 |

The largest partial versus full coefficient discrepancy was 7.87 × 10⁻¹⁰ in Euclidean norm relative to the full result, with denominator one for zero solutions. The check fails above 10⁻⁶. Independent tests compare forward and transpose actions, diagonals including periodic DOFs, tensor quadrature factorization and boundary lifting. The highest-degree pass checks small systems. It gives no conditioning or memory guarantee for larger systems.

## Comparison and visualization

- **Generated PDEBench regression.** The 375 filenames on both mesh types gave 750 groups of four original methods, or 3,000 solutions. The run used 24, 6 or 4 intervals per axis by dimension, every third cell for NOEM and five transient frames. Mesh fingerprints, field and time digests, steps and ranges matched the single-method inventory from 0.3.0.dev1 byte for byte. The SHA-256 of the unsorted JSON lines in preset order is `a4282f46d5f644afa117830001928a4114c88d61e419fbe2c147208880466988`. This uses generated inputs and the existing 85 fitted operators. It supplies no external accuracy score.
- **Package replay.** The full regression used the final numerical solver sources in a private copy. Subsequent code edits affected chart ranges, mesh overlays and presentation. The packaged implementation also matched all 96 solutions for the first filename of every family plus `Sod6.hdf5` on both meshes. All 44 subsets of two to four original methods on four explicitly supplied meshes passed the protocol in the [previous verification](pdebench-comparison.md#matched-numerical-checks).
- **New and original methods together.** All eight advection and five Darcy presets ran on both mesh kinds, for 26 HTTP groups. Every group combined neural prediction and NOEM on three selected cells with two degree-two methods. Advection used upwind DG and SUPG. Darcy used tensor mixed and spline on structured meshes, DPG and hybridized mixed on unstructured meshes. At three saved times for advection and one for Darcy, an independent five-point Gauss–Legendre rule per axis evaluated `Solution.at` on the NOEM partition, using a Duffy map for triangles. The peak absolute discrepancy over 580 full-domain norms and pairwise distances was 3.56 × 10⁻¹⁵, under the 10⁻¹⁰ threshold.
- **Observation separation.** The synthetic advection HDF5 fixture exercised both point interpolation and lumped input projection. The four degree-two transport methods ran at resolution 24 on an unstructured grid, with seven saved frames. All 24 explicit observations, including intermediate times, gave finite spatial errors and archive-grid RMS values. Solution digests and job records stayed unchanged.
- **Raw readings.** Node.js 26.12.0 used the shipped `checkField` and `nativeValue` on fresh JSON for all 371 configurations above. Five random interior points per graph, seed 349, at the first and last available frames gave 3,800 scalar checks including fluxes and residuals. The maximum absolute difference divided by one plus the absolute reference value was 1.95 × 10⁻¹⁵ or less. References came from the Python fields or cell indicators. This checks the polynomial data path at sampled points. Rendered pixels are for interpretation.
- **Browser.** Chromium headless shell 156.0.8078.4 ran 130 FEM, 90 comparison and 110 original layout checks, plus 30 checks opening the three [saved studies](../finite-elements.md#first-study). The widths spanned 320 through 1,440 CSS pixels. The three main flows captured 24 PNG exports. They covered curve fitting, flat maps, surfaces, orthogonal slices, signed differences, common probes, playback, opening individual fields and returning to the same viewport. Zoom checks included native mouse and two-touch dispatch, keyboard controls, drag, rectangle, reset, 64× clamping and changed image exports. Invalid refinement inputs, missing models, corrupt JSON, job cancellation and partial results were exercised.
- **Recovery.** Before handoff, the idle 0.3.0.dev1 history was backed up locally. Restoring it with the new implementation on a disposable port reproduced 14 completed jobs, 27 pairs of native NPZ and JSON downloads and eight sets of numeric comparison data. All 77 items matched byte for byte, including the listing and the 14 job descriptions. Separate four-way adaptive Poisson and Burgers trials ran on a disposable port. Regular workbench history remains temporary and holds at most 20 jobs.

### Commands and artifacts

The [command registry](../COMMANDS.md#development-checks) gives the build and headless browser prerequisites. Use a disposable service for browser checks and the authorized local operator directory for the original methods. `DATA` below denotes the synthetic fixture directory. Use a fresh output directory for each run. The two terminal sessions share the thread settings above.

```sh
python -B -m scientific_solvers serve --port 8893 --models "$MODELS" --data-dir "$DATA"
```

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --output "$OUT/fem" --fem
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --output "$OUT/groups" --comparisons
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --output "$OUT/inputs" --observe-training
python -B scripts/check_methods.py --models "$MODELS" > "$OUT/groups.jsonl"
```

The inventory check ran the last command in sequential batches of 25 filenames with `--files`, preserving the original index for the seed. Compare to the output of the same script with `--serial` in the previous release. Local auxiliary scripts under `.local/fem-zoom-01/` retain the additional cross-checks, browser traces, migration checks and hashes. The integration checks used disposable ports only.

```sh
ruff format --check . tools/ss-os
ruff check . tools/ss-os
python -B -m mypy
for f in src/scientific_solvers/workbench/static/*.js scripts/browser.js
do
  node --check "$f"
done
python -B -m pytest -q
python -B -m unittest discover -s tools -v
tools/ss-os validate
tools/ss-os next
python -B scripts/check_context.py
git diff --check
"$BUILDER" -IB -m hatchling build -t wheel -d "$BUILD"
"$BUILDER" -IB -m hatchling build -t sdist -d "$BUILD"
```

The workflow checks require the full checkout. The builder used the existing isolated Hatchling 1.32.4 interpreter. Ruff 0.17.1 and mypy 2.4.0 checked formatting, lint and types. The wheel contains 67 product files including ten frontend assets, plus four metadata entries. The source archive includes the examples, tests, guides and evidence. The inventory check verifies every member, the wheel RECORD, file digests, allowed paths and relative links. Both archives exclude training files and private models. The separate private offline bundle includes the original 85 operators. Existing user-trained weights remain outside the bundle.

In the extracted source tree, with `WHEEL_DIR` pointing to the extracted wheel, `PYTHONPATH="$WHEEL_DIR" python -B -m pytest -q -o pythonpath=. --tb=short` passed all 659 tests. The basis and convergence tables matched the checkout output. Package-level checks covered the numerical tutorial, workbench assets and saved studies.

### Corrections during verification

A browser run opening the restored history reported an interrupted fetch. A diagnostic run also captured Chromium `ERR_NETWORK_CHANGED` during initial asset loading. The listing, fields, application and worker remained available. A clean run completed 800 sequential reads on the spare port. All 13 prior jobs with fields opened on the main port and supported zoom and reset. The service retained the same 14 entries, including the job without a saved field.

The follow-up change touches the application loader, the request function and the browser exercise. The page now offers **Reload** during initial connection. A network interruption can trigger one retry after 150 ms for GET, preview and setup reads. The browser test interrupts a comparison request and checks recovery. It also interrupts a submission and checks that no second submission is sent. A lost submission response can leave the job running. Check **Runs** before starting another job.

The first isolated workflow run lacked the repository-only research plan. All 15 workflow tests passed at repository root. A preview timeout in an earlier browser run prompted clearer timeout diagnostics and a full rerun. The saved-study check was corrected to expect a single overlay for two curves. Its original assertion incorrectly expected two canvases. An early long compatibility run was interrupted, so outputs were checked in smaller batches against the reference prefix before concatenation. Only complete passes contribute to the figures above.

## Internal engineering review

Codex reviewed the exact product subject in a separate pass on 16 December 2026 under the existing development delegation. The sorted SHA-256 inventory covers 141 files, including product code, verification scripts, tests, examples, the decision and the guides. Its SHA-256 is `721ed4ae95dce9e465d470405a89e65d0573e5605aa1a0446c06cf0e913a91a4`. This report and its handoff card are excluded to avoid self-reference. The previous 103-file subject matched before editing. In the original checkout verify with `sha256sum --quiet -c .local/fem-zoom-01/subject.sha256`.

1. Checked the space dimensions, orientation, local forms, boundary lifting, positive coefficients, solver restrictions and the distinction between condensed and reconstructed unknowns against the basis, patch, balance and convergence tests.
2. Traced every advertised study method to an executable kernel. Checked unsupported combinations and resource limits before assembly. Reviewed the pilot mesh, matched time grids and one-sided traces in grouped studies.
3. Checked that solver and display meshes, cell ownership, interpolation, full-domain norms and the analytic reference remain distinct. The browser never uses observed outputs to choose a solver. A successful solve leaves validation unverified.
4. Verified the change inventory, prior format reader, package data and session restore. Reopened the first review for the interrupted local read. Rechecked the three revised frontend and browser test files against the updated subject. The numerical source files stayed byte-identical. The same Codex identity performed development and the review. Internal engineering acceptance applies to this local scope only.

**Verdict.** Accepted for local use under the stated limits. This covers the documented CPU methods and workbench observations. See the [limits](../finite-elements.md#method-coverage-and-limits) before extending a mesh, boundary condition or element family. No production model was trained, no sealed study field was read and no external release, certification or client acceptance is implied. Tiny disposable fitting fixtures in the existing tests have no effect on prepared operators.
