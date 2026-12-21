# ADR-0005 · PDEBench product scope

**Accepted scope.** The owner explicitly specified these four requirements on 15 December 2026 UTC. The owner directed autonomous execution. Codex recorded the decision and performed the internal review.

## Decision

Limit the active PDE toolbox to continuous finite elements, discontinuous finite elements, neural operators and neural-operator elements (NOEM). Support structured and unstructured meshes. Include all PDEBench examples. Remove extra product functionality.

This changes the active product scope of the [Poisson pilot](ADR-0003-poisson-pilot-api.md) and the [proposed migration](ADR-0004-toolbox-boundaries.md). The historical study, its approvals, gates, original evidence and restrictions on external disclosure retain their meaning. The [evaluation distinction](ADR-0001-baseline-decisions.md) and [repository and environment constraints](ADR-0002-repository-and-environment.md) still apply.

## Implementation and consequences

Codex interpreted “all examples” as every filename and equation family in the [pinned PDEBench download catalogue](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_download/pdebench_data_urls.csv). New examples upstream require a reviewed inventory change. File coverage, generated trials, reading public initial data and official benchmark evaluation require separate evidence.

One distribution serves the Python API, command line and English workbench. The earlier product entry points and solver choices have been removed. The [historical study](../../OS.md) uses its original revision for reviewed source identities. Use that revision in a separate checkout for historical experiments. Carrying the old implementation in the product would retain the methods the owner asked to remove.

The P1 discretizations, supported domains, operator architectures, default resolutions, filenames and serialized formats are engineering choices for this development version. No additional public stability, licensing, publication or client acceptance decision is recorded here.

## Verification

See the [development card](../../tasks/pdebench.md), [method design](../overview.md) and [verification record](../../reports/pdebench.md).
