# Finite element library and zoomable solution views

The owner requested a complete library of finite element methods with MFEM as the reference and zoom controls for solution plots on 16 December 2026. Codex leads development and review under the standing delegation. This product work builds on the [comparison workbench](method-comparison.md) and is independent of the historical research schedule.

## Scope and development plan

Use the [finite element spaces and discretizations listed by MFEM](https://mfem.org/features/) as the coverage target. The [examples](https://mfem.org/examples/) guide choices of equations and observable quantities. Implement the mathematics independently in the toolbox. Document supported dimensions, orders and meshes for each path. Separate method coverage from compatibility with a specific runtime, hardware backend, mesh format or third-party solver.

| Step | Deliverable | Acceptance check |
| --- | --- | --- |
| 1 | Zoom controls for individual plots and comparisons, with pan, reset, keyboard and touch support | Redraw the axes, fields, mesh, probes and downloads consistently. Check 1D curves, flat maps, surfaces and 3D sections. Keep comparisons synchronized. |
| 2 | Reusable Python spaces, quadrature, fields, forms and linear algebra | Cover H1, L2, H(curl), H(div), traces and rational splines. Check dimensions, conformity, integration, orientation, operator identities and invalid input. |
| 3 | Classical and mixed Galerkin, discontinuous Galerkin, isogeometric analysis, discontinuous Petrov–Galerkin, hybridization and static condensation | Solve manufactured problems. Compare independently assembled methods, reconstructed solutions, convergence and conservation. Check vector problems and discontinuous traces. |
| 4 | Adaptive mesh refinement and partial assembly from the [example selector](https://mfem.org/examples/) | Measure the effect of solve, estimate, mark and refine cycles. Compare quadrature-based matrix actions and solutions against global assembly. Cover conforming and broken interface spaces. |
| 5 | English workbench, solver interface and examples | Offer applicable methods, independent order controls and comparisons. Preserve native solution data and the existing PDEBench, neural and NOEM workflows. Reject incompatible settings clearly. |
| 6 | Verify, review and deliver | Run browser, numerical and package checks. Verify saved session recovery before updating the local service. Record limitations and acceptance evidence. |

## Boundaries and verification budget

Work in a private copy under `.local/fem-zoom-01/` with source and session backups. Preserve the active loopback service and its ten existing jobs during development. Use the existing CPU environment, at most four disposable local services, up to four concurrent method runs per case and one BLAS thread per worker for verification. Keep individual verification problems below 100,000 unknowns and individual convergence series to six refinements or fewer. Bound any additional generated PDEBench coverage to 750 grouped cases per pass, with existing frozen models and the same simulation limits. Stop and diagnose nonfinite fields, excessive allocation, unexpected reference access, mismatched downloads or session changes. No environment changes, new training, external compute, publication or historical study access are needed.

## Evidence and handoff

Codex completed steps 1–6 and accepted version 0.4.0.dev0 in a separate review on 16 December 2026 in Asia/Shanghai under the standing delegation. The [library and zoom guide](../finite-elements.md) maps all six reference spaces and nine techniques to their implementations. The [verification record](../reports/fem-zoom.md) includes equations, measured convergence, exact commands, test conditions, corrections and limits.

- The 103-file comparison subject matched at the start. The private development area at `.local/fem-zoom-01/` retains the initial 165-file snapshot and Git status. Of 74 new or modified files, 72 are covered by the product review and two record this handoff and its evidence. Verify the 141-file review with `sha256sum --quiet -c .local/fem-zoom-01/subject.sha256`. The inventory SHA-256 is `721ed4ae95dce9e465d470405a89e65d0573e5605aa1a0446c06cf0e913a91a4`.
- All 659 package tests passed on the extracted wheel. The 88 basis comparisons, 33 convergence series, 371 study configurations, 3,800 offline graph readings and 360 browser layout checks passed. The original methods reproduced all 3,000 solution records on 750 generated groups. A further 26 groups combined new and original methods on both mesh types.
- The active history grew from ten to fourteen completed jobs during development. A private restore on a separate port recovered all fourteen, with byte checks on the 27 solution pairs and eight comparison payloads. The handoff verified the original PID, idle history, pending connections, checkout and file digests. Both Linux and Windows reached the updated service. Read-only browser checks opened all 13 jobs that had fields, including eight comparison groups, and tested zoom and reset. The remaining entry records training. Session recovery is local to this upgrade. Save fields before ending a normal server session.
- The development wheel and source archive belong in `dist/`. The private offline ZIP and its checksum belong under `.local/scientific-solvers/`. The 85 previously prepared models remain unchanged. No model or user result belongs in the distributable package.

Open the [local workbench](http://127.0.0.1:8765/), refresh an existing tab and use **Open** with [the Poisson comparison](../../examples/poisson-comparison.json). The [adaptive example](../../examples/poisson-adaptive.json) and [time-dependent example](../../examples/wave-comparison.json) are ready to run. For a new physical case, the next bounded check is to refine the mesh and time grid and compare the requested observable to an independent reference. The current methods have the geometric, order and boundary restrictions in the guide. There is no change to the historical study, publication or client authorization.
