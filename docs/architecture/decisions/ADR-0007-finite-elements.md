# ADR-0007 · Native finite element fields and zoomable plots

**Accepted** on 16 December 2026 by Codex under the [internal development delegation](../../development/workflow.md#codex-delegation). The owner requested a finite element library guided by MFEM and zoom controls for solution views. Codex selected the interface, numerical representations and verification boundaries.

## Context and scope

The published [MFEM features](https://mfem.org/features/) identify six families of spaces and seven discretization techniques. The discretization selector in the [MFEM examples](https://mfem.org/examples/) also includes adaptive mesh refinement and partial assembly. These lists determine the coverage table in the [library guide](../../finite-elements.md). We implement these mathematical constructions independently with NumPy and SciPy on the CPU. The decision makes no claim of MFEM API, application, parallel solver or device compatibility.

This extends [ADR-0005](ADR-0005-pdebench-scope.md). The owner’s new request supersedes the earlier restriction to the continuous and discontinuous finite element choices for numerical methods. Extend that scope to the finite element techniques above. Include a separate example gallery so that every family has an applicable problem. The original P1 orders were implementation choices. Keep the four existing PDEBench choices, pinned file list, two mesh kinds and the neural and NOEM contracts. [ADR-0006](ADR-0006-method-comparison.md) retains its group, progress, storage and cancellation rules. Its P1 norm formula applies to the original fields. Native polynomials need a higher-order rule on the common partition.

## Decision

Use `scientific_solvers.fem` for reusable spaces, forms, fields and algorithms. The study interface composes compatible methods through `methods_for` and `settings`. The physical query owns no basis, assembly or solver settings. `FEM_EQUATIONS` is independent of the file catalogue. Read inputs only from the user's data or a documented source function. An optional Poisson pilot builds one conforming mesh for all methods and parameter cases. It uses residuals from the first input. Analytic comparisons observe completed fields and cannot select a solver, change the mesh, train a model or promote validation status.

Keep data-only `field/1` storage for prior runs. `field/2` carries native coefficient histories and method-specific auxiliary data. The field checks the basis, history and mesh association on construction. Loading also verifies the coarse values against the restored polynomial field. The independent Python NURBS interface allows rational geometry. Toolbox studies use one identity patch with unit weights, so restriction to each sampling simplex remains polynomial. A future general patch archive will need explicit geometry data and its own format review.

The workbench records per-method `fem` settings and optional shared `adapt` settings in a version 1 study. Older versions do not understand these settings. Plot data preserve discontinuities, original cell provenance and method-specific box boundaries. Zoom changes the observation window. It leaves the solve, integration domain and numeric downloads unchanged. Comparison probes use the same physical point across methods.

## Consequences and verification

Local polynomial and vector spaces require more memory than P1. Enforce interactive limits before assembly and cap visualization refinement separately. Keep the Python forms available for controlled larger experiments. Krylov convergence, a small residual, reference error and external acceptance remain distinct.

See the [development card](../../tasks/fem-zoom.md) and [verification record](../../reports/fem-zoom.md) for basis checks, method equivalence, convergence, browser tests, packaging and local migration. Codex reviewed this technical decision in a separate pass under the standing delegation. The implementation and supplied examples are subject to the checks and review in the verification record. No environment changes, publication or historical study access follow from this decision.
