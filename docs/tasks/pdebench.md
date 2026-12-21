# PDEBench toolbox redesign

Owner request of 15 December 2026. A single supported Python distribution and English workbench serve continuous and discontinuous finite elements, neural operators and neural-operator elements (NOEM). Cover structured and unstructured meshes and all examples in the [PDEBench download index](https://github.com/pdebench/PDEBench/tree/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_download). Retire other solver paths, product demos, duplicate packages and obsolete controls. Keep the separately reviewed study and the owner's documents intact.

## Execution plan

| Step | Work | Evidence required |
| --- | --- | --- |
| P1 | Consolidate package, command and version. Retire extra methods and duplicates. Separate the historical review from the current product. | Clean imports, old names absent, previous seals reproducible |
| P2 | Inventory official families, variants, parameters, storage layouts and field axes. Specify equation and mesh contracts. | Exact filename coverage against pinned metadata, input validation, bounded sample reads |
| P3 | Implement simplex meshes, continuous P1, discontinuous P1 with numerical fluxes, diffusion, sources, pressure constraints and boundary handling. | Geometry invariants, patch tests, refinement, conservation, shock and failure checks |
| P4 | Implement learned field operators and reusable neural elements. Keep training separate from inference and keep reference targets out of prediction. | Artifact round trips, mismatched data rejection, independent examples, trace and full field comparisons |
| P5 | Provide the same catalogue, controls and solutions in Python, CLI and the English workbench. Include region selection, runs, cancellation, sweeps, observations and export. | End-to-end jobs, downloads, browser interaction and layout checks |
| P6 | Run coverage and accuracy experiments, package checks and a removal audit. Record precise scope and limits. | Reproducible matrix and numerical results, tested distribution, current guides |

Each family needs executable physics on both mesh types. Catalogue coverage, numerical accuracy, official data access and pretrained model coverage are separate claims. Small generated tests do not establish benchmark scores. Do not fetch full collections or open the private study's sealed fields. Existing research gates and acceptance conditions are unchanged.

## Verification budget

Run on the existing local CPU and CUDA device. Use at most seven concurrent CPU label workers and a single GPU with at most two fitting processes. Each standard solve has a 50,000 step limit. The directory check covers exactly 3,000 generated runs. Limit supplementary training to the four field families with the largest development discrepancies and compare candidates on development seeds before a fresh final check. Use individual public sample-zero inputs from explicitly named, non-test files for reader checks. Stop an experiment on invalid data, a nonfinite field or a failed artifact check. Leave every private study sample unopened.

## Additional numerical review

The initial real-input checks showed strong damping of velocity in compressible flow on coarse grids. Evaluate a bounded change of the dissipative term for periodic gas dynamics on independent contact waves, a smooth viscous vortex and discontinuous data. Require conservation, positive density and pressure, successful near-vacuum and shock tests, and complete matrix checks. If selected, regenerate the affected training pairs and models, reserve a new evaluation seed block and retain the original measurements for comparison. Use the same host limits and keep the original solver state in the private recovery area until review completes.

## Additional smooth-flow checks

On the first six-family analytic check, shallow-water and incompressible velocities showed appreciable damping. Evaluate the shared selective dissipation for wet shallow water and a reduced viscosity on the incompressible predictor. Use the same simple wave, periodic Taylor–Green vortex, hydrostatic force and stationary fields, plus generated radial dams and long random runs. Test positive depth, conservation in closed boxes, weak divergence, tracer bounds, velocity and pressure errors on both mesh types. Keep an option only if its smooth-field differences improve substantially and stability and balance checks hold. Limit this investigation to three variants per family, 90 minutes of local experimentation and one replacement fit per affected default. Keep the existing worker limits. Preserve original measurements. Retrain affected models only on fresh CG pairs before the independent evaluation. Repeat affected rows in all matrices.

## Additional observation check

The first comparison sampled published observations only at solver vertices. A coarse solution can match those values and miss variation inside cells. Also evaluate each prediction at the original file coordinates, with a stated DG trace convention. Use the same time bracket. Report per-channel RMS, reference RMS and relative difference on the original grid alongside the existing finite element norm. Verify both directions with affine fields, jumps, a deliberately missed oscillation and the same 57 final training snapshots. Preserve the existing controls and all fitted weights. No new target files are required.

## Input transfer check

Coarse point sampling can turn a high-frequency initial mode into a uniform signal. Check an explicit lumped P1 projection from transient archive fields to both mesh types. Use the actual simplices. Require constant reproduction, positive density and pressure, preservation of the source quadrature integral under the lumped test weights and lower alias amplitudes for manufactured unresolved modes. Reject uncovered nodes. Preserve nodal interpolation as the default. Do not select any transfer rule from evaluation labels. Verify the supported input layouts and compare both transfers on the same initial data before any optional comparisons with training snapshots. Preserve every trained model and all previous comparisons. The projection is a data transfer within the four approved methods.

## Larger 2D and 3D finite element check

Inspect the cost of the linear system used to filter wave increments in 3D. A direct sparse factorization on tetrahedra can fill many more entries than the original mass and graph terms. Compare the original factorization with a diagonally scaled operator iteration on strictly dominant forms. Require a proved contraction bound, componentwise residual checks, agreement on identical generated trajectories, preservation of mass and energy, and evidence of lower memory use and wall time before adoption. Retain the original direct path for other forms. Do not change any physical coefficients, trained models or solver choices. Use the existing host, one numerical thread per comparison, a private baseline, generated inputs for optimization and only the previously selected training examples for separate refinement measurements.

Also test the same assembly and contraction for large 2D flows against the same criteria. Extend the existing structured CG sequences through 128 intervals in two dimensions and 32 in three dimensions. In 3D, repeat the refinement with both transfers. These are fixed evaluations. Keep all existing off-grid comparisons in the record.

## Input representation before a run

The first 32-interval 3D flow still has large velocity differences at the final time. Separate the error present at initialization from subsequent simulation effects. Give Python and the mesh setup panel a direct way to check the chosen transfer on a local file, without time integration or any target read. Use the actual simplex connectivity, report each available input component separately, and check both mesh types. Keep generated runs free of extra controls. Test an unresolved signal, nonuniform permeability, zero reference norm, file forcing, incomplete observation channels and invalid data. Repeat the measurement at the existing structured flow resolutions using only previously cached initial fields. No measurement may choose a solver, mesh, physical coefficient or model.

## Coverage of frozen field operators

The first independent numerical evaluation checks the eleven default models. Extend it to every distinct physical configuration. Compare frozen predictions with separate CG solves on the identical generated input and mesh, with the same held-out seeds already fixed for the defaults. Exclude transient frame zero. Report absolute errors and reference norms as well as ratios, including small denominators. Count a fixed profile once per mesh type. No model selection, retraining or solver change can use these measurements. Keep one result for every physics key and link it to an example filename. Use at most four concurrent workers for this verification.

## Training cache consistency

The staged preparation used separate label caches as the gas and water discretizations changed. Check whether each frozen model can be traced to the inputs generated by the current recipe. Regenerate the input arrays from every random stream. Independently solve the first example of each block, compare the complete predicted trajectory with the cached label and record any differences. Retain all original files privately. Protect future reuse with an explicit recipe identifier, mesh fingerprint, sample layout and content digest checked before fitting. Test rejection of stale blocks, corruption, substituted meshes and missing fields. Use a single active cache only after verification. Do not retrain from any evaluation case.

## Independent discontinuity check

For the seven published Sod initial profiles, measure the final difference from the self-similar inviscid limit. The preset viscosities stay at 10⁻⁸. Verify the limiting reference by mass, momentum and energy balances at the stated horizons and test the stationary and moving contacts separately. Use 48, 96 and 192 intervals, both mesh types, four methods and one fixed geometry seed. This yields 168 comparisons. Check extrema and report absolute and relative RMS by channel, including undefined ratios for exact zero fields. Stop on a failed conservation check, nonphysical field or step budget. Use no test observations. Keep the analytic comparison outside the product and leave all four forward methods and model weights unchanged.

## Space and time errors in 3D

The rotating shear uses a single spatial coordinate. Add a periodic oblique vortex with a variable entropy along its axis, an exact advective shift and a pressure gradient balancing the centripetal acceleration. Test the reference independently by the differential conservation laws. For CG, DG and NOEM compare default time stepping with half the minimum observed step, on 4, 6 and 8 intervals per direction and both mesh types. Extend CG to 12, 16 and 24 intervals per direction. Evaluate the initial field, both final fields and their difference in physical space. Use relative fluctuation norms so that the mean velocity cannot mask the error. Keep this experiment outside the product. It requires no data or model training. Limit it to 48 trajectories, at most six simultaneous local processes with a single numerical thread each and the existing step budget. Stop on nonphysical data or violated conservation. Keep the existing operators and meshes fixed.

## Evidence and handoff

Codex completed P1–P6 and reviewed version 0.3.0.dev0 on 16 December 2026 (Asia/Shanghai) under the owner's delegation. See the [toolbox entry point](../../README.md), [supported inputs](../pdebench.md), [numerical design](../architecture/overview.md), [command registry](../COMMANDS.md), [measurements and review](../reports/pdebench.md) and [machine-readable results](../reports/pdebench-metrics.json).

- One package now owns the Python API, CLI and English six-step workbench. Both mesh types and all four methods run all 375 filename presets in the upstream index pinned at `4ff3e3a4aa1561721b5571fa3a048a0a463e0568`. The 375 names identify 85 physics configurations in 11 families.
- The 3,000 generated cases, 680 runs with workbench defaults, 488 runs from 61 non-test HDF5 inputs and 448 repeated transient runs with projected inputs all completed. The extracted wheel and local model collection reproduced the 4,616 records and 436 two-grid comparisons. The [shock experiment](../reports/pdebench.md#shock-and-contact-profiles) adds 168 independent comparisons. The [oblique vortex](../reports/pdebench.md#a-three-dimensional-vortex-with-variable-density) adds 24 pairs on two time grids. Its relative velocity change from reducing the step was below 0.00063, much smaller than the spatial errors. Keep analytic and matched-CG errors separate from execution status.
- The revised gas discretization required 13,184 new CG pairs for 36 operators. Water and incompressible flow used 5,120 new pairs. Retaining the other 47 operators gave 85 local artifacts. All 41,536 generated inputs were reconstructed. One trajectory from each of 755 training blocks was independently replayed. A separate 1,108-case evaluation used frozen models. No PDEBench test file was opened.
- All 302 toolbox tests passed locally. The browser check covered 375 presets and 110 layouts. The separate historical tooling retained its 15 tests, 145-event study and S25 blocker. No historical schedule credit, external release, license or client acceptance follows.

The [internal review](../reports/pdebench.md#internal-engineering-review) covers 93 files. The SHA-256 digest of `.local/pdebench-01/subject.sha256` is `8cd49d8c6f75c1ee827e092d81d261fd73df09681afedd927e350205e47f5b0f`. From the repository root, `sha256sum --quiet -c .local/pdebench-01/subject.sha256` checks the private inventory.

Use `PYTHONPATH=src python -B -m scientific_solvers serve` from the checkout. The default inputs are generated. Use the [data guide](../pdebench.md) for a specific local sample. Physics changes can require a new model. The distribution packages exclude local weights. The verified model directory is `.local/scientific-solvers/models`. The preparation cache, private operator archive and private offline distribution remain under `.local/scientific-solvers/`. Source and wheel builds belong in `dist/`. Source recovery, pre-change checksums, raw logs, staged models and retired deliveries stay under `.local/pdebench-01/`. The historical study baseline is commit `6714fa890f4155ee7f06198ca721a00a4b18d903`.

**Accuracy limits and follow-up.** The supported domains are intervals and axis-aligned boxes with conforming simplices. NOEM uses experimental learned local responses. Grid refinement does not retrain the frozen field operator. Large velocity and pressure discrepancies persist, particularly for 3D gas and neural incompressible flow. The Darcy and scalar reaction training files also merit caution. These exercises do not produce a PDEBench score. For a quantitative use, check spatial resolution and the matched control at the intended parameters. Keep stored final labels out of any tuning.
