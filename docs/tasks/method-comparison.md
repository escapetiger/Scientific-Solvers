# Compare simulation methods in the workbench

The owner requested simultaneous multi-selection and comparison figures on 16 December 2026. Codex leads implementation and independent review passes under the existing delegation. The [PDEBench baseline](pdebench.md) supplies the four solvers, both mesh types and the English six-stage interface. This is a product task, separate from the historical research schedule.

## Development plan

| Step | Work | Acceptance check |
| --- | --- | --- |
| 1 | Extend the study with an ordered choice of two to four distinct methods. Keep single-method studies and their separate matched CG control. | Validate reopened setups, preview each discretization, identify missing models, enforce per-method limits, keep NOEM regions and time bounds scoped correctly. |
| 2 | Run the selected methods concurrently on one shared input per case. Process parameter values in order. | Recover progress, explicit errors, partial outputs, history and downloads by case and method even when completion order varies. Stop the containing process on cancellation. |
| 3 | Align continuous, discontinuous, neural and enriched fields for offline comparison. | Preserve both DG traces. Account for NOEM refinements. Check common physical times, exact P1 norms, zero reference fields and selected cases against independent evaluations. |
| 4 | Add method selection and synchronized results. | Overlay 1D curves. Align 2D fields and 3D sections on a shared scale. Provide change of baseline, signed differences, common probes, playback, image export and single-result inspection. |
| 5 | Verify, review and deliver. | Run tests, browser flows, numerical comparisons and package checks. Preserve the existing workbench history and record evidence, limitations and the local entry point. |

## Boundaries and verification budget

One active workbench job runs in a child process with at most four method threads. Each case uses the same physical problem, initial data or HDF5 sample, coarse mesh, time horizon and output frame grid. Methods may take different internal steps. Existing simulation budgets and method-specific limits apply. A difference from a chosen baseline measures disagreement. It supplies no accuracy certificate. Keep all reference observations outside prediction. Do not select or refit models from comparison results.

Use the existing local CPU environment and frozen weights. Keep the 50,000-step limit and use at most four independent local test services. Use generated inputs, synthetic HDF5 and existing model checks. No external compute, data downloads, environment changes, publication or historical study access are required. Develop in a private copy while the live service is running. Verify recovery of the five existing jobs before any service change. Keep pre-change sources and checksums under `.local/method-comparison-01/`.

## Coverage experiment

Cross the 375 pinned presets with both mesh types and all four methods on the existing small verification meshes. Use the original generated seed sequence and five observation frames for transient problems. Select every third cell for NOEM. Compare the 3,000 solutions from 750 grouped jobs with independent single-method runs from the frozen 0.3.0.dev0 wheel. Verify field, time and mesh identities and the displayed final scalar and pairwise distances. Run one loopback comparison service per mesh type and at most four additional single-threaded CPU processes for the serial reference results. Use the same frozen weights. Stop on invalid states, lost methods, mismatched identities or failed numerical checks. Keep individual records private and limit each pass to the 750 groups. This checks execution and preservation of the existing methods.

Use an additional 44 small generated runs to cover every nontrivial subset of the four methods on a transient example in each spatial dimension and on a steady example. Use a disposable 24-value advection sweep with two independently generated training samples per parameter to check the maximum of 96 output slots, ordering and archive retrieval. These small fixtures support software checks only.

## Evidence and handoff

Codex completed and reviewed steps 1–5 on 16 December 2026 in Asia/Shanghai under the existing delegation. Version 0.3.0.dev1 is ready for local use. The [comparison guide](../pdebench.md#comparing-methods), [architecture](../architecture/overview.md#multiple-methods-in-one-study), [commands](../COMMANDS.md#multi-method-workbench) and [verification record](../reports/pdebench-comparison.md) cover the workbench, solver and observation contracts.

The starting inventory matched all 93 entries in the private 0.3.0.dev0 review. Before updating the local service, Codex restored all five completed Burgers jobs on a disposable port and compared the native NPZ and JSON downloads byte for byte. The migration uses a private snapshot. Normal server sessions continue to use temporary storage.

The four methods produced 3,000 matching solutions over 750 grouped cases. All 44 additional subset runs and the 96-slot sweep passed. Both the checkout and extracted wheel passed 324 tests. The final wheel passed 90 comparison layout checks and 110 existing workbench layout checks. The [internal review](../reports/pdebench-comparison.md#internal-engineering-review) records the first return, correction and separate acceptance pass. Its 103-file subject has SHA-256 `681382262509982da39e6ed066967bddb35f14c3f17e10b91a085d8ceac18b00`. Check the local inventory with `sha256sum --quiet -c .local/method-comparison-01/subject.sha256` from the repository root.

The loopback service at [port 8765](http://127.0.0.1:8765/) was updated after the original session was verified idle. It retains all five entries. The owner can refresh an open tab and use **Method → Compare methods**. The first example in the comparison report reproduces the four Burgers curves. A useful next check for any new mesh or physics setting is to repeat the run at higher spatial resolution and verify the observable of interest against an independent control.
