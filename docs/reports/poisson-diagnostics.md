# Poisson diagnostic calibration

S17 · Development only · [Frozen thresholds and measured totals](../../research/contracts/poisson-calibration.json)

## Scope and predeclared rule

Event 92 fixed the primary assembled diagnostic before calibration. Use only the selected S11 Poisson model, 32 uniform subdivisions per axis, the stated P1 representation and the S10 calibration population. Changing model, mesh, diagnostic implementation, input population or target requires reassessment and fresh calibration on permitted data. No OOD coverage claim. The [runtime test](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/src/scientific_solvers/poisson_indicators.py) requires a finite nonnegative relative residual, boundary discrepancy at most 1e-10 and a valid cutoff. Missing or unusable evidence cannot support acceptance.

The assembled diagnostic evaluates the relative Euclidean FEM system residual, including assembly of the physical operator and right-hand side. The alternative evaluates the interior five-point approximation of minus conductivity times the Laplacian in reference coordinates. The horizontal term carries the inverse squared width. Both use the prescribed forcing and boundary trace without a reference solution. Invalid fields are rejected. The stencil cannot detect a corner error from its interior equations. A separate trace check is essential.

For each method compute the 64 calibration differences between continuous relative spatial L2 error and runtime residual. Take their 62nd smallest value, at rank ceil(0.95 times 65), and subtract its positive part from 0.05. Reject all if negative. This rule controls the observed discrepancy using a high order statistic. It does not impose a conditional error guarantee among accepted cases. The offline process computes calibration errors first, fixes cutoffs and then assesses validation. Both populations were predicted before assessment in a separate namespace with no label store. The validation set previously selected model weights.

## Results

| Diagnostic | Cutoff | Calibration coverage | Calibration cost | Validation coverage | Validation cost |
|---|---:|---:|---:|---:|---:|
| Assembled | 0.04743467 | 64/64 | 2.121 s | 32/32 | 3.263 s |
| Five-point | 0.04866443 | 64/64 | 0.588 s | 32/32 | 0.273 s |

Both diagnostics had zero boundary failures and zero false accepts. For each, the false acceptance count per accepted query and per scheduled query was 0/64 on calibration and 0/32 on validation. The descriptive 95% Wilson intervals are 0–5.66% and 0–10.72% respectively. Corresponding coverage intervals are 94.34–100% and 89.28–100%. Neither population contained an inaccurate nominal prediction. These results cannot show that either diagnostic detects bad predictions. Hold the assembled primary choice fixed. Separate fault injection is needed to exercise recovery.

Timed totals include field checks, diagnostic work and native cleanup, excluding prediction, model loading, storage and offline reference integration. Query order followed the frozen roster with validation first. Within each query the order of the two methods alternated. The first assembled call took 2.223 s including native initialization. Across all 96 calls assembly and residual evaluation took 5.384 s, versus 0.861 s for the stencil. The ordered measurements are single-process development observations. No speedup guarantee.

The [script](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/poisson_diagnostics.py) records all query evidence before the offline pass. The [tests](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/tests/test_poisson_indicators.py) cover missing evidence, nonfinite values, a wrong corner, invalid calibration membership, order statistics and deliberately perturbed hidden errors. Calibration relies on the selected model and verified analytic assessment for these designated groups. No sealed test field is read.
