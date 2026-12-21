# Testing finite elements on Basics and PDEBench

Scientific Solvers 0.5.0.dev0 · local CPU verification on 16–17 December 2026 in Asia/Shanghai · Codex under owner delegation

## What to try

Start with the [fixed mesh study](../../examples/advection-degrees.json). On six irregular intervals, the degree-8 upwind DG solution had a final L² error of 3.27 × 10⁻¹⁰ using 54 spatial DOFs. [Refine the mesh](../../examples/advection-convergence.json) to estimate the observed order at fixed degree. **Apply to PDEBench** carries the eligible methods and base grid into a generated benchmark setup. For the reverse trip, choose **Check in Basics**. The [guide](../finite-elements.md) covers transfer of settings, signed error plots, zoom, exact probes, saved studies and offline viewing.

[Equation selector](basics-equations.png) · [Error maps](basics-errors.png) · [Mesh study](basics-convergence.png) · [Degree study](basics-degrees.png)

All numerical observations here use generated inputs, analytic data, synthetic file fixtures or existing models. No official benchmark score, production model retraining, client validation, private test labels or paid compute were involved.

## Approximation and convergence

For each time-dependent problem, compare the numerical polynomial and exact solution at the **last saved time**. Use element quadrature and the physical Jacobian. Compare vector components separately and take their Euclidean combination where noted. Display sampling, shading and zoom play no part in this integral. The mesh error slope uses the ratio of successive measured maximum diameters. It can be negative, or undefined if the mesh does not shrink or either error lies below the resolution test. Time integration, flux, smoothness and stabilization matter.

As a separate check, [35 strong-form tests](../../tests/test_basics.py) differentiated the analytic profiles at seven interior points each. These used shifted, unequal intervals, non-default parameters, finite differences independent of the FE assemblers and a residual tolerance of 8e-6. They also checked initial values, zero initial velocity, periodicity and essential traces as applicable. All 35 passed.

### Raise the degree

With speed 1, unit amplitude, sine phase π/4, period 1, final time 0.25, 11 saved frames, mesh seed 0 and the degree-dependent Taylor step, the [degree example](../../examples/advection-degrees.json) gave these results.

| Degree | CG DOFs | CG L² error | DG DOFs | Upwind DG L² error |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 6 | 1.32e-1 | 12 | 1.16e-1 |
| 2 | 12 | 9.42e-3 | 18 | 8.05e-3 |
| 4 | 24 | 6.45e-5 | 30 | 5.15e-5 |
| 6 | 36 | 2.84e-7 | 42 | 2.04e-7 |
| 8 | 48 | 6.66e-10 | 54 | 3.27e-10 |

The broader `--degrees` sweep used all 19 analytic problems on structured and unstructured meshes. It used 6, 4 and 2 intervals per axis in 1D, 2D and 3D respectively, seed 5, and degrees 1 through 6, 4 and 3 respectively. Methods comprised 30 CG, 30 DG, 10 tensor CG, 10 tensor DG, four Nédélec and four Raviart–Thomas series, plus two each of tensor edge and flux elements. The combined L² error decreased at every increase in degree in all 92 series, covering 372 solves. Each series held the diameter fixed, increased the DOF count, and left the mesh slope empty. The heat and wave cases used Radau IIA.

### Refine the mesh

The 1D sweep used 4, 8, 16 and 32 intervals, both mesh types, seed 5, three frames for transient problems and default physics. All 144 series ended with lower error than on the coarsest grid. The table gives the **last** slope on uniform grids from the 576 solves. It uses overintegrated native fields, Taylor stepping for advection, Radau IIA for heat and wave, and Galerkin fluxes with Radau IIA for smooth viscous Burgers.

| Model and discretization | p = 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Advection, CG | 2.00 | 1.98 | 4.00 | 3.93 | 6.00 | 5.89 |
| Advection, SUPG | 2.15 | 2.98 | 4.03 | 5.01 | 6.01 | 7.06 |
| Advection, upwind DG | 2.03 | 3.00 | 4.01 | 5.04 | 6.00 | 6.99 |
| Advection, central DG | 2.01 | 3.05 | 4.50 | 5.01 | 6.75 | 7.02 |
| Burgers, CG | 1.98 | 2.99 | 3.97 | 4.99 | 5.95 | 7.04 |
| Burgers, DG | 1.98 | 3.01 | 3.95 | 5.01 | 5.92 | 7.07 |
| Heat, CG | 2.00 | 3.00 | 4.00 | 5.00 | 6.06 | −1.37 |
| Heat, DG | 2.00 | 2.99 | 4.00 | 5.00 | 6.05 | −1.64 |
| Poisson, CG | 2.00 | 3.00 | 4.00 | 5.00 | 4.61 | −1.74 |
| Poisson, DG | 2.00 | 2.99 | 4.00 | 4.99 | 5.19 | −1.89 |
| Wave, CG | 2.00 | 3.00 | 4.34 | 5.31 | 6.52 | — |
| Wave, DG | 2.00 | 2.99 | 4.34 | 5.04 | 6.54 | — |

The unstabilized CG advection slopes at even degree are about one below p+1. For degree-6 Poisson and heat, the four errors at 16 intervals were between 3.6e-14 and 2.1e-13. They increased to between 1.2e-13 and 6.6e-13 at 32 intervals. The wave errors at that resolution reached 2.9e-14 for CG and 1.8e-14 for DG. Treat slopes that small in absolute error with caution. The convergence of a smooth periodic scalar test does not predict the order on a shock.

The `--transport` sweep used 4, 8, 16 intervals per axis in 2D and 2, 3, 4 in 3D. All 54 planar and 50 spatial series ended with lower error than on the first grid. The 312 solves include oblique velocity, CG, SUPG, upwind and central DG, cell constants and structured tensor elements. Maximum absolute mass drift for the translations was 7.29e-15 on lines and 2.09e-16 for the multidimensional checks, both rounded up.

### Formulations and storage

- The catalogue and study engine exercised 243 applicable FEM model, mesh and formulation combinations at default settings and all 243 at the largest advertised interactive degree on two cells per axis. The latter shortens nonlinear PDEBench runs to time 0.0001 with two frames. Each case checked preview, frame count, all values and available native arrays after NPZ reload, analytic availability and the JSON size bound. The largest of the default views was 12,096,796 bytes. All 29 partial-assembly comparisons passed, with maximum relative coefficient difference 7.87e-10 against assembled solves.
- [Independent basis comparisons](../../scripts/check_bases.py) with Basix 0.11.0 covered 88 polynomial spans, with peak defects 3.14e-14 for values and 5.38e-14 for gradients, rounded up. [Formulation checks](../../scripts/check_fem.py) cover 33 refinement sequences. [Time integration tests](../../tests/test_fem_collocation.py) include a dense stage reference, inhomogeneous boundary lifting, temporal order and a smooth nonlinear solution.
- A [material interface test](../../tests/test_fem_elliptic.py) placed a 1,000:1 conductivity jump at x = 1/2. For CG, symmetric, incomplete and nonsymmetric IP on triangles and boxes at degrees 1, 2 and 4, all 24 cases reproduced the piecewise polynomial within 1e-11 in L² and 2e-10 in gradient L². At all three interface midpoints both traces agreed with the value 0.125 to 1e-10 and with k ∂u/∂x = 1 to 1e-8.
- Offline probes compared the actual JavaScript field evaluator against Python on the same 515 exported fields, including auxiliary fields, analytic modes and high-degree nodes. The largest scaled difference among 10,115 comparisons was 4.31e-15. An exported DG degree-96 Poisson field was also opened in Chromium and probed after zoom. Invalid node counts were rejected.

## Applying the same methods to PDEBench

The [equation catalogue](../../src/scientific_solvers/catalog.py) owns the model metadata and physical input conventions. [Solver settings](../../src/scientific_solvers/discretizations.py) own applicability, formulations, defaults and degree validation. The same [study engine](../../src/scientific_solvers/studies/__init__.py) handles the workbench, CLI and Python. Repeated degrees identify runs in the study, without creating an algorithm per order. The [architecture](../architecture/overview.md) describes the weak forms and data flow.

The [advection kernel](../../src/scientific_solvers/fem/transport.py) serves translated analytic profiles, the sampled benchmark and a reduced NOEM mass solve. The [scalar conservation kernel](../../src/scientific_solvers/fem/conservation.py) serves both periodic Galerkin Burgers cases with explicit viscosity conventions. The elliptic forms take a scalar coefficient or sampled permeability. Nonlinear balances use the same polynomial lattice in Bernstein coordinates for positive masses, with model-specific fluxes, pressure constraints and admissibility checks. The graph scheme remains available for outflow and discontinuities. A higher trial degree alone does not increase information in a sampled initial field.

### Numerical regression

- The [full-duration check](../../scripts/check_basics.py) used CG and DG at p = 2 and 3, 24, 6 or 3 intervals per axis by dimension, mesh seed 2 and five frames on both mesh types. All 72 runs across the nine nonlinear families reached their requested end time. Values and native coefficients matched on archive reload. The maximum balance diagnostic was 1.14e-13 on the 32 cases with that diagnostic. It applies to periodic Burgers and gas conservation here. Reactions, open boundaries and other constraints require different checks.
- The [dynamics checks](../../scripts/check_dynamics.py) produced 36 refinement series, 18 dam observations and 72 stability cases. [Shock checks](../../scripts/check_shocks.py) produced 168 records. [Additional refinement](../../scripts/refinement.py) produced 12 scalar or elliptic and 18 gas series. Synthetic advection HDF5 transfer and observation exercised 24 combinations of two transfer rules, four formulations and three saved times. Subsequent reference values were read only for explicit observations.
- A [frozen operator check](../../scripts/verify_operators.py) covered the eleven default families, both meshes and 162 prediction/control pairs. Across the 52 relative component comparisons against the numerical control, the smallest was 0.00207 for structured diffusion-sorption concentration and the largest was 0.875 for unstructured incompressible pressure. These are control discrepancies. High disagreement remains a limitation. Existing weights were preserved. New generated training labels carry a new recipe ID so a fit cannot silently mix sources.

### Matched runs

With the preserved 85 fitted models, all 375 preset filenames ran on structured and unstructured meshes. Each of the 750 groups used CG, DG, neural and NOEM with the same generated input. The [runner](../../scripts/check_methods.py) fixes the realization seed at 10001 plus the preset's catalogue index. It uses 24, 6 or 4 intervals per axis by dimension, every third cell for NOEM and five frames for transient problems. A direct serial replay made the same 3,000 solves as the threaded groups. For both, mesh, sampled solution and time digests, step counts and value ranges matched exactly. The ordered JSON lines each have SHA-256 `73f66485b9f053fb570825619547f8d4fdb55b4fc0090803ee790fea02dde664`. One interrupted worker partition resumed from complete, individually verified pairs. The last six filenames in that partition were run afresh. The final check required each filename and mesh exactly once per run.

### Interpreting a replay

At the 0.4.0.dev0 [handoff](fem-zoom.md) the ordered 750-record inventory had SHA-256 `a4282f46d5f644afa117830001928a4114c88d61e419fbe2c147208880466988`. Against that baseline, all 3,000 mesh fingerprints and observation time arrays matched. 775 field digests and 79 step counts changed. The field count includes roundoff-level changes. No frozen neural field digest changed. A previous NPZ retains the original field. Re-running a study invokes the current discretization.

| Change | Scope of observed differences |
| --- | --- |
| Degree-dependent Taylor transport, CG stabilization on graded lines and matching NOEM control | CG, DG and NOEM on all 16 advection inputs. Maximum change in either reported range endpoint was about 0.013 for CG. |
| Common diffusion forms with conductivity-weighted interior penalties | Ten Darcy inputs. The largest change in a DG range endpoint was 2.374. The material-interface check above validates a manufactured transmission solution. It cannot certify accuracy on arbitrary sampled permeability. |
| Shared diffusion, Bernstein balance operators and roundoff in step selection | DG on 548 incompressible cases, 72 scalar reaction-diffusion, 47 gas, 24 Burgers, two sorption, two two-species and two shallow-water inputs. Equal field ranges can conceal different interior samples. |

## CPU measurements

A local Intel Core i7-11800H ran the same [timing script](../../scripts/measure_basics.py) with Python 3.14.8, NumPy 2.5.4 and SciPy 1.18.1. The baseline was the preserved 0.4.0.dev0 tree. The next column uses the shared high-order implementation during development. Each invocation uses a fresh process, one thread per BLAS library, a first sample and the median of five additional samples. Times below are milliseconds for one operation. First calls may include setup and shared caches from an earlier operation in the process. Measurements are indicative, dependent on hardware and load, and exclude browser rendering.

| Operation | First, old | First, new | Median, old | Median, new |
| --- | ---: | ---: | ---: | ---: |
| 2D Poisson, CG p3, 16 × 16, solve | 26.65 | 20.76 | 20.16 | 17.76 |
| Same field, analytic error | 24.47 | 2.20 | 22.96 | 1.40 |
| 2D heat, CG p3, 14 × 14, 21-frame view | 312.00 | 27.41 | 290.83 | 29.05 |
| 2D wave, DG p3, 14 × 14, 21-frame view | 342.18 | 101.29 | 359.81 | 102.31 |
| 1D benchmark advection, CG p1, 128 intervals, solve | 81.80 | 11.21 | 87.23 | 8.37 |
| 1D benchmark advection, DG p1, 128 intervals, solve | 157.55 | 11.23 | 160.65 | 10.06 |
| Burgers, DG p1, 96 intervals, solve | 51.56 | 87.78 | 59.21 | 51.75 |
| 2D compressible flow, DG p1, 10 × 10, time 0.012, solve | 99.32 | 74.46 | 108.54 | 83.82 |

A second, sequential replay used the final wheel and the same baseline with nine timed repetitions after the first call. The heat view fell from 270.01 to 32.07 ms and the wave view from 383.13 to 118.86 ms. CG Poisson analytic error took 20.90 and 2.45 ms, with solve times of 18.15 and 17.96 ms. Benchmark advection took 101.43 and 10.38 ms for CG, 165.02 and 10.65 ms for DG. Low-order DG Burgers went from 54.40 to 60.86 ms in this second run, reversing the small gain above. The gas solve went from 114.18 to 110.91 ms.

The faster field operations reuse reference evaluations over cells and frames, gather nodal data directly and avoid gradients in value-only calls. Advection timings include a change of time discretization. Burgers was slower on the first invocation. Avoid inferring a general speed ratio from these runs.

A separate check compared two drafts of 0.5.0.dev0, before and after bounded Taylor map evaluation. On unstructured line advection with four cells, mesh seed 3, three frames, p = 64, final time 0.04 and 1,048 steps, one CG solve went from 7.405 s to 0.0534 s and DG went from 1.656 s to 0.0441 s. The largest absolute coefficient change in the 20 matched comparisons through p = 128 was below 6e-14. The last two-cell p = 128 cases at time 0.02 gave errors of 2.24e-15 and 1.21e-12 respectively. This is a stress test of the line implementation. Useful degree depends on conditioning and resource limits.

## Reproduction

Use an existing Python 3.14 environment. The [command registry](../COMMANDS.md#development-checks) gives the formatting, test, source and browser commands. The following reproduce the numerical runs from the project root. `MODELS` denotes a local directory with the original 85 operators. Use fresh output filenames. In a wheel check replace `PYTHONPATH=src` with the extracted wheel path. For baseline timing invoke the same script with `PYTHONPATH` pointing to the preserved 0.4.0.dev0 sources.

```sh
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m scientific_solvers study examples/advection-degrees.json --output degrees.zip
python -B -m scientific_solvers study examples/advection-convergence.json --output rates.zip
python -B -m scientific_solvers study examples/advection-convergence.json --paired 1D_Advection_Sols_beta0.1.hdf5 --output paired.zip
python -B scripts/check_basics.py
python -B scripts/check_basics.py --transport
python -B scripts/check_basics.py --degrees
python -B scripts/check_basics.py --applications
python -B scripts/check_bases.py
python -B scripts/check_fem.py
python -B scripts/check_examples.py
python -B scripts/check_examples.py --highest
python -B scripts/check_examples.py --partial
python -B scripts/refinement.py
python -B scripts/refinement.py --gas
python -B scripts/check_dynamics.py
python -B scripts/check_dynamics.py --dam
python -B scripts/check_dynamics.py --stability
python -B scripts/check_shocks.py --models "$MODELS"
python -B scripts/verify_operators.py --models "$MODELS" --workers 2
python -B scripts/check_methods.py --models "$MODELS" --serial > serial.jsonl
python -B scripts/check_methods.py --models "$MODELS" > grouped.jsonl
cmp serial.jsonl grouped.jsonl
python -B scripts/measure_basics.py --repeats 5
python -B scripts/measure_basics.py --repeats 9
```

The local run partitioned the preset list with `--files`, restored catalogue order and compared the two complete inventories. Comparisons used generated fields. The diagnostic HDF5 fixture held an artificial advection profile only. With Node.js 26.12.0, all three [probe pipelines](../COMMANDS.md#development-checks) completed using the same evaluator as the browser.

## Workflow verification

Chromium headless shell 156.0.8078.4 ran against disposable loopback services. The four maintained [browser flows](../../scripts/browser.js) passed 460 layout checks. Basics and the finite element library covered 130 each, method comparison 90 and the main workflow 110. These included the 375 filenames, selection and restoration of library drafts, degree and flux changes, analytic probes and signed errors, linked zoom, slices, adaptive meshes, cancellation, partial results, downloads and an explicit synthetic observation. A separate set exercised all six current JSON examples, the three prior examples and the high-order field across ten widths each, for 100 additional layout checks.

An isolated port restored 20 jobs from an idle 0.4.0.dev0 session. The 113 checked records included 40 NPZ and JSON pairs and 12 comparison payloads. Chromium reopened and zoomed all 18 successful jobs, including 12 multi-method comparisons, without submitting any work. The same disposable service then ran a four-method Burgers job, a 16-solve mesh study including DG0 and a four-method adaptive Poisson check. Its pilot mesh grew from 72 to 162 cells.

The extracted wheel ran all three README Python examples. Six JSON examples and five paired applications completed in CLI tests. All 68 results in the eleven ZIP files were readable and finite. Each CLI view matched `save_view` after NPZ reload, including 3D advection, degree-96 Poisson and smooth Burgers. The portable view contains numeric reference coefficients where available. Loading the file transmits no field to the server.

During development, tests caught a periodic degree-one ordering mismatch, a non-contiguous DG cell gather, missing time integration metadata in old saved setups and the need for separate active ranges in signed error displays. These paths now have regression checks. A repository-only workflow check needed the complete study records in the checkout. The product distribution deliberately omits those records.

## Limits

The [interactive limits](../finite-elements.md#method-coverage-and-limits) bound dense blocks, frame storage and sparse systems. The kernel accepts an integer degree, while machine precision and work limits bound meaningful computations. CR remains a specific first-degree element. Maxwell and grad-div use trace-conforming spaces. The existing neural models have a fixed fitted domain and the NOEM reference host uses continuous degree one. Neither operator has an artificial polynomial degree control. The discontinuous local trace, spatial quadrature, reference norm, relative error and solver residual convey different information. An execution success carries no automatic accuracy threshold.

## Internal engineering review

Subject: 9f4a255a9386b5d65c399cb3835ef5442ace36e8a3cbb33838277b3786706a0c

On 17 December 2026 in Asia/Shanghai, Codex reviewed the exact local product in a separate pass under the owner's delegation. The starting revision was `6714fa890f4155ee7f06198ca721a00a4b18d903` with 321 pending Git entries. The baseline was the reviewed 0.4.0.dev0 working tree. This subject is the SHA-256 of a sorted, project-relative SHA-256 inventory of 168 files. The [handoff](../tasks/basics.md) and this report are recorded separately. Two retired paths are checked for absence.

1. Traced every catalogue entry to its validated options and solve path. The Python, CLI and browser study paths share configuration and execution. Legacy names are accepted at compatibility boundaries. A static check found no cycles in top-level imports across 65 modules. With Torch, meshio, Basix, h5py and the HTTP server unavailable, 156 CG and DG configurations, an analytic study, a paired application, 3D advection and portable field export worked on the extracted wheel.
2. Checked manufactured fields against the equations, degree elevation, cell ordering, side-dependent traces, interface flux, time integrators, periodic conservation and the separate pressure and gas constraints. The last review compared the observed orders, high-order node and archive checks and all 750 direct and grouped benchmark records to their retained inventories.
3. Checked the separation of profile generation, training and reference observation. Verified failure paths for inconsistent degree tags, missing models, incompatible meshes, unsupported orders, insufficient resource limits, cancellation and malformed results. Checked saved setup and view recovery, comparison field identities, shared axes and history recovery with the isolated server.
4. The first package review exposed an old `h1` lookup in the standalone comparison example. The example now uses the labels from `MatchedFields` and has a dedicated regression test. The changed example and test were reviewed again. All 1,032 tests passed both from source and against the extracted wheel using tests from the source distribution. Formatting, linting, type checks and JavaScript syntax checks passed. The 19 documented CLI examples and the two numerical guides' self-contained Python samples ran successfully.
5. The wheel contains 78 product files including 12 static assets plus four metadata records. File bytes and RECORD digests matched. The source archive includes examples, tests, scripts, selected guides and reports. The archives exclude models, data, private job records and the separate historical study. Local offline use has a separate bundle with 85 original model files.

This review covers the CPU implementation and local workbench under the stated limits. External accuracy, broader platform performance, deployment and publication are outside the decision.

Verdict: accept
