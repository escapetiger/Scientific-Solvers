# Four workspaces for schemes, operators, orchestration and benchmarks

The owner requested four named workspaces on 17 December 2026. Work starts from the [operator handoff](operators.md). Codex plans, implements, verifies and reviews the internal product under the existing delegation. The historical S study remains separate.

## Scope and development plan

| Phase | User outcome | Evidence |
| --- | --- | --- |
| 1. Separate numerical definitions | Configure a reusable finite element scheme. Use it as a solver, a source of training or validation trajectories and a component of a scheduler. | Preserve all existing formulations and settings. Compare generated data with direct solves, including the explicit reduction of broken traces to nodal observations. Exercise invalid grids, incompatible formulations and high-order limits. |
| 2. Compose and trace | Select regional NOEM, route a query using fitted input statistics, or check an operator prediction against a configured scheme. Reuse an operator, launch training or take a trial checkpoint back to a composition. | Exercise both branches, compare returned data with direct calls, reject incompatible weights, and distinguish query diagnostics, execution and independent validation. No file labels may enter a routing decision. |
| 3. Evaluate methods | Browse standard PDEBench and analytic verification cases, compare methods and compositions on the same inputs, report per-field scores, missing references, failures and cost. | Check metrics against direct quadrature and offline file observations. Exercise saved comparisons, sweeps, multiple realizations, downloads and case identity. Distinguish numerical agreement from accuracy. |
| 4. Reorganize the web experience | Four English tabs with distinct entry points and steps, direct URLs, in-session drafts, shared model and method libraries, contextual run history and cross-workspace actions. | Exercise direct entry and navigation at desktop and mobile widths. Test saved plans, cleanup, old links, interrupted and failed jobs and reciprocal handoffs. Restore local job and operator history. |
| 5. Verify and deliver | Cover Python, CLI, HTTP, browser and offline use. Document decisions, migration and limits. | Run regression tests, numerical experiments and browser scenarios. Inspect an exact product inventory in a separate review, verify clean local archives and restore the idle service without changing existing weights or jobs. |

### Predeclared checks and budget

Use the existing environment, BLAS threads limited to one, at most four verification groups, a single small GPU check at a time if needed, up to 2,000 optimizer updates per fit, 1,000 configurations per numerical sweep and four concurrent participants per individual comparison. Keep generated cases, synthetic HDF5 fixtures and copied weights in private storage below `.local/workspaces-01`. No remote service, new packages, production data, historical observations, external publication or paid resources are required. Preserve the pre-existing working tree. Refuse a live transfer if the service or checkout has changed without a new review.

Exercise all eleven application families and both mesh types on generated inputs with fixed seeds. Require finite fields, repeatable route selection and agreement with direct component solves. Include zero reference, threshold, missing model, stale version, invalid configuration, incompatible mesh and partial-failure cases. Compare an analytic solution against the existing integrated norm. Exercise the 375-entry pinned catalogue, measuring synthetic or generated behavior separately from file-based observations. For a generated advection demonstration, use the periodic unit interval, fixed seed 811, time horizon 0.25, 16–32 intervals, up to six saved frames, 8–32 training and 2–8 validation pairs. Check the selected teacher against its native finite element fields. Use development observations only, no performance or accuracy target inferred from the outputs. Record exact settings and limitations with the results.

### Extended integration sweep

Before the full catalogue integration run, group the 375 preset paths by the model's physics signature. Use the first filename in each of the expected 85 groups. For every group run both mesh types with 16, 8 or 3 intervals per axis in dimensions 1, 2 or 3, mesh seed 4501, generated input seed 910501, the preset horizon and five saved frames for transient cases. Use one comparison with CG1, DG1, a local frozen field operator and all-cells NOEM and a second comparison with the two DG1-based routes, using the illustrative limits 2.0 and 0.10 from the example. This gives 340 comparisons with at most four participants each. Discard temporary ZIPs after inspecting them. Check shared CG1 absolute L² scores, file identities, finite fields, method order, action traces and equivalence of routed outputs to the direct component within 10⁻¹² absolute and relative tolerance. Report any failures by preset and mesh without dropping them. These checks use generated profiles and evaluate software behavior only. Use no archived observations or optimization against these cases.

### Mesh correction

The first pass reached the generated BlastWave case on both three-interval grids and the input guard correctly rejected them. The grid vertices all lie outside the prescribed ball of radius 0.05 in normalized coordinates. Retain that failure in the report. Repeat with the default four intervals for BlastWave only. This keeps the prescribed radius, physics, seeds, methods and thresholds unchanged. Check both grids for support before solving and test that a three-interval grid remains an explicit error in preview. Do not change the other cases.

### Additional offline measurements

Check shared HDF5 observations using synthetic advection files only. The group endpoint must read the selected frame once for all completed methods, reject changed initial inputs before reading it, and leave saved scores, decisions and job state unchanged. Check a batch containing one missing sample. For a separate browser fixture, use three periodic sine profiles with one, two and three cycles on the unit interval and constant speed 0.1, a 129-point file grid and observation times 0, 0.45 and 1.3. Use the 32-interval advection example with six saved frames and four participants. Verify time interpolation, equal-case aggregation on matched samples, explicit failure rows and independent downloads. No fitted weights or thresholds are changed.

### Interactive limits

On a disposable loopback server loaded from the wheel, exercise a benchmark with seeds 11 through 34 inclusive and four participants. Use the periodic advection preset with speed 0.1, 16 structured intervals, five frames, CG1, the fitted field operator and two gates with DG1. Check all 96 outputs, the last case, CSV, ZIP, chart navigation and SVG export. Reject a 25th input, repeated seeds and a fifth participant separately.

### Optional dependency boundaries

Repeat the three-epoch advection example once on the available local CUDA device. Keep all other settings fixed and check that the exact selected weights work in both strategies with the CPU inference engine. Exercise inference, both branches and the classical data generator in an isolated interpreter with optional dependencies unavailable. Keep CPU and CUDA weights separate and make no bitwise cross-device claim.

### Ready-to-run comparisons

Verify the independent three-method example and the fitted-model example. The latter uses the speed 0.1 advection preset, 32 unstructured intervals, mesh seed 4501, five saved frames, input seeds 11–16, DG1, the prepared field operator and the two routes with the same components. Limits of 1.0 and 0.1 are for demonstration only. Check 24 outputs, native field identity with the selected component, the exported weight pins and the common CG1 baseline. Do not change these limits based on the observations.

## Evidence and handoff

Codex implemented all five phases and performed a separate read-only review of the exact product inventory on 17 December 2026 in Asia/Shanghai. Under the existing development delegation, Codex accepts version 0.7.0.dev0 for private local development. This is an internal software decision. It grants no client approval, data access, publication authority or accuracy certification.

- The starting checkout was the existing dirty tree at `6714fa890f4155ee7f06198ca721a00a4b18d903`. The earlier 201-file operator inventory and its handoff were verified first. Development used a separate local copy. The transfer guard checks the original inventory, Git status, active work, stored responses and model tree before exchanging any reviewed file. No unrelated file is selected for transfer.
- The 226-file review inventory has SHA-256 `ef3949c6efd433b545bdb51f62c7cf0a22b8c3dc35618f88a483a1186d9d8cc6`. It covers all source, browser files, tests, examples, scripts, tools, packaging, CI, the architecture decision, user guides, four screenshots and the [case table](../reports/workspaces-sweep.csv). This handoff and the [verification report](../reports/workspaces.md) have separate checksums. The corresponding wheel has SHA-256 `01d03e47e34e2c042d18bc4ce1f52805e619f927205b549e45ade1bf2f458479`.
- The review traced scheme validation and sampling (`schemes.py:184–262`), generated data staging and cancellation (`lab/worker.py:89`, `lab/data.py:226–406`), checkpoint identity (`lab/imports.py:122`), query-only composition (`orchestrators.py:24–219`), workspace restrictions and exact pins (`studies/specification.py:205`, `studies/jobs.py:114`) and independent evaluation (`studies/worker.py:266`, `studies/jobs.py:496`). The dependency graph remained acyclic. The reviewed source, extracted wheel and contents served on the pilot port agreed.
- Review and integration work resolved stale component previews (`workbench/static/composition.js:174`), failure to restore the original strategy when returning a new model (`workbench/static/app.js:1708`), and recovery from an underresolved initial ball on import (`inputs.py:166`, `workbench/server.py:381`). A selected model now displays its version once. The browser regression checks the selected option and its full fingerprint. Matched score coverage (`studies/scores.py:38`) prevents comparisons on disjoint subsets. The file observation endpoint verifies a common input and shares one frame across a case.
- Source and wheel runs each passed 1,217 pytest tests. Six browser suites against the wheel passed 760 layout checks across ten widths. The separate 24-case test verified all 96 result downloads against the ZIP. The CPU example and a short CUDA repeat verified training, checkpoint selection and both routing rules. The [report](../reports/workspaces.md) records thresholds, the first sweep's two mesh failures, corrected runs and the limits of the evidence.
- The isolated restoration rehearsal matched 113 saved responses for 20 jobs, 40 fields and 12 comparisons, plus two operator records and checksums for 110 local model-directory files. New jobs ran on disposable ports only. Keep the existing job snapshots local. Save results before ending a normal server process.
- Local builds belong in `dist/`. The standalone bundle is `.local/scientific-solvers/Scientific-Solvers-0.7.0.dev0.zip`. It adds only the new guide, integrity metadata and the existing 85 prepared model files to the reviewed source distribution. It excludes private trials, local datasets, job history and research material.

### Local verification record

Use [the report](../reports/workspaces.md#reproduction) for portable commands. For local evidence, `ROOT` is the checkout and `B` is the absolute path to `.local/workspaces-01`. Checks use the existing Scientific Solvers interpreter and the single-thread settings in the report. The following commands identify additional checks in the development copy or restored checkout.

```sh
sha256sum --quiet -c "$B/subject.sha256"
sha256sum --quiet -c "$B/handoff.sha256"
python -B "$B/inventory.py"
python -B "$B/review.py"
python -B "$B/verify_sweep.py"
PYTHONPATH="$B/verified-wheel/wheel" python -B -P "$B/device_flow.py"
PYTHONPATH="$B/verified-wheel/wheel" python -B -P "$B/routes.py" "$B/routes.zip"
python -B "$B/verify_observations.py" multi-obs-01.log
python -B "$B/batch.py"
python -B "$B/verify_service.py" 8765 src "$B/live-a"
python -B scripts/check_context.py
tools/ss-os validate
tools/ss-os next
python -B -m unittest discover -s tools -v
```

The observation and batch helpers check the associated disposable services on ports 8895 and 8893 while the recorded jobs are still present. The file check uses `fixture.py` and `observe-group.js`. The boundary check uses `large-batch.js`. They are isolated from the user's service. The restoration checker compares the original snapshots before any new work. See `review-static.log`, `review-tests.log`, `wheel-qa.log`, `wheel-examples.log`, `device-01.log`, `browser-packaged.log`, `run-batch-limit-b.log`, `batch-zip.log`, `check-observations-01.log`, `sweep-source-qa.log`, `routes-check.log` and `pilot-final.log` in the private evidence directory. The distribution checks use `artifacts.py` to check wheel RECORD and exact source members, and `pack.py` to verify the 85 default weights against the earlier bundle. The normal development environment is unchanged.

Open the [workspace guide](../workspaces.md) or the [six-input routing example](../../examples/benchmark-routes.json). A bounded next scientific study would freeze the scheme, model and diagnostics for one family, choose limits using a separate calibration partition and report coverage, error and total cost on independent inputs. No benchmark measurement from this release should become an operational threshold.
