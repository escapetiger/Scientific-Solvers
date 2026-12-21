# ADR-0008 · Basics, PDEBench and configurable finite elements

**Accepted** on 17 December 2026 in Asia/Shanghai by Codex under the [delegation](../../development/workflow.md#codex-delegation). The owner requested separate Basics and PDEBench equation collections and generic methods whose degree is a solver setting. Codex selected the representations and verification design below.

## Scope

This decision supersedes the fixed P1 engineering choice in [ADR-0005](ADR-0005-pdebench-scope.md), the distinct-method-only restriction in [ADR-0006](ADR-0006-method-comparison.md) and the separate finite element gallery and duplicate method IDs in [ADR-0007](ADR-0007-finite-elements.md). It retains their mesh, input isolation, observation, trial-space, cancellation, storage and zoom principles. Earlier results and research approvals keep their original meaning.

## Decision

1. Keep models independent of discretizations. The Basics collection provides controlled profiles, including analytical translations, a nonlinear periodic wave and manufactured vector problems. PDEBench retains the pinned 375 presets. Two model libraries can use the same operator with different data and coefficient conventions. Transfer only compatible solver and generated mesh settings in an explicit [paired study](../../finite-elements.md#equation-libraries).
2. Resolve a user-facing group to one formulation and integer degree. The public solve takes a method ID and a degree. New studies use `cg` or `dg` in place of separate P1 and higher-degree buttons. Mathematical alternatives such as different fluxes, tensor spaces and static condensation remain selectable in solver settings. Keep the old spellings at input and restoration boundaries. No new method ID encodes a degree.
3. Reuse scalar diffusion and transport kernels, including in the reduced NOEM host and its full control. Use the same polynomial lattice in stabilized nonlinear elements with a positive Bernstein mass. Private fast paths may exploit constant gradients or vertex numbering at degree one. Specialized spaces and neural architectures have their own supported domains.
4. Share validated studies between Python, CLI and the English workbench. A `study/1` comparison label such as `dg@3` identifies a run. Repeated orders must be distinct. A convergence study either doubles interval counts per level on generated grids or raises degree on one fixed grid. It has a fixed input profile, no competing refinement or sweep, and no training or reference-driven runtime policy.
5. Preserve `field/1` and `field/2` readers. Store line interpolation sites with the native coefficients in `field/3` for Gauss–Lobatto fields. New optional JSON observations provide numbers for known analytic profiles, never executable expressions. Keep norms independent of screen sampling.

## Consequences

The default FEM degree is two on Basics and one on PDEBench for `cg` and `dg`. PDEBench still starts with sampled input. Legacy setups can be opened, but evolving algorithms and roundoff can change recomputed values. A saved NPZ preserves the actual computed field. Applications may use a more restrictive degree range than the underlying spaces to bound allocation and interactive work. A polynomial degree, a measured convergence rate and a validation decision are separate facts.

The [task and handoff](../../tasks/basics.md) and [verification record](../../reports/basics.md) describe the checks, review subject and remaining limits. This decision covers local development and provides no license, release, client consent, production training or historical test authority.
