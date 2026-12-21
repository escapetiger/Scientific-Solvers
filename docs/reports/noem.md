# NOEM · numerical checks and cost

Historical evaluation of 0.2.0.dev1 on 15 December 2026. [Motif design](../architecture/noem.md) · [Data and identities](noem-evidence.json). The workbench, tooling and command names in this receipt describe the earlier build. Use [the current commands](../COMMANDS.md) for the redesigned package.

**What worked.** One frozen rectangular operator supplied the trace and load responses for Poisson, transient heat and a transformed Darcy equation. One separately fitted perforated element served one to 100 openings. Traces matched at the prescribed nodes. In the 132 workbench solves the largest relative nodal difference from the matched full P1 control was 3.17 × 10⁻⁶, on heat. A deliberately broken operator failed the full check despite a tiny reduced residual.

**What limits the benefit.** On the measured CPU, 100 openings reduced the system from 97,499 to 20,699 free unknowns. Warm medians were 663 and 396 ms. A single opening favored full P1. On regular rectangles exact static condensation had the lowest warm median for both tested equations. A smaller system can have denser rows. The measurements do not support a general speed advantage.

## Explore the data

Run `python -I -S -B toolbox/tools/noem_report.py noem.html` from the repository root, using a fresh output name. Open the file directly in a modern browser. The report builder checks the source inventory, layout dimensions and timing medians, then embeds the measurements. Select any of the fifteen audited layouts, inspect the convergence curves and change the number of repeated calls. This only recalculates the cost estimate. Use the workbench to solve new equations.

## What was measured

The [paper](https://www.nature.com/articles/s43588-026-00974-2) supplies the central idea, the two bar problems, the insulated motif and the nonlinear permeability law. This implementation uses its own hard-trace networks, training data, quadrature and solvers. It also extends the mixed construction to backward Euler heat steps. The rectangular and perforated operators represent fields on fixed local triangulations. The online solve still evaluates and checks those fields. This is a development study of reusable elements. It gives no reproduction claim for the published weights, sampling distribution, efficiency results, arbitrary geometries or physical data.

- One CPU rank on an Intel Core i7-11800H with one BLAS thread, Python 3.14.8, NumPy 2.5.4 and SciPy 1.18.1. All solver arithmetic used binary64. No GPU or remote execution.
- Training seeds 3701–3703. Development streams 3711–3714. Frozen diagnostic streams 3721–3724 for bars, rectangles, openings and Darcy traces. The 27-entry scientific inventory has SHA-256 `729c7e86cd990e91384105aad5b379d57e3ebcc8e3795f465bc9ebda27d0c4f6`. The [JSON receipt](noem-evidence.json) includes the entries in order, raw timing samples, per-case diagnostics and package hashes. Local weights are excluded from the deliverables.
- All new observations are synthetic. Named examples and deterministic edge cases were visible during development. New random draws were held out until the scientific inputs were frozen. No tuning used the diagnostic draws. Local labels for line and plate audits were regenerated from the original training seeds. Their model digests match the development ones. The rectangular weights from the checkout, isolated package example and self-contained launcher have the same digest on this installation.
- Unless otherwise indicated, relative nodal errors divide the Euclidean difference by the reference norm with a 10⁻¹² floor. A matched control shares a mesh and physical data. It measures the change due to the learned extension. Finer grids and analytic fields address different sources of error. No result here uses the official test archive.

## Independent local checks

| Element | Training problems | Fresh problems | Largest relative difference |
|---|---:|---:|---:|
| Quadratic line | 64 | 32 | 5.93 × 10⁻¹¹ |
| Periodic line | 64 | 32 | 9.70 × 10⁻⁹ |
| Rectangular patch | 2,176 × 112 | 128 | 7.05 × 10⁻⁸ |
| Insulated opening | 128 | 32 | 5.70 × 10⁻⁸ |

All met the planned 0.005 limit. Each line problem used 49 fresh nonuniform observation sites and an adaptive flux primitive. The rectangular checks drew geometry, mass weight, boundary values and interior weak loads independently, and used a separate triangle assembly. The median relative difference was 5.23 × 10⁻⁹. The ring comparison used disjoint trace data on the trained geometry. This does not test a different hole shape or resolution.

## Bar examples

The bar audit evaluated an independent flux primitive with adaptive quadrature and integrated the final field and physical derivative errors using 160 Gauss points per segment. Training and solve rules are in the [line design](../architecture/noem.md#line).

| Problem | Relative L² value | Relative L² derivative | Largest one-sided flux difference | Maximum free gradient |
|---|---:|---:|---:|---:|
| P1, quadratic NOE, P1 | 3.03 × 10⁻¹³ | 8.12 × 10⁻¹¹ | 5.20 × 10⁻¹⁰ | 5.55 × 10⁻¹⁷ |
| Eight identical periodic NOEs | 1.79 × 10⁻⁹ | 4.14 × 10⁻⁷ | 3.45 × 10⁻⁶ | 1.39 × 10⁻¹⁶ |

- On `[0,3]`, conductivity on the central unit segment is `1+3t(t−1)` and the exterior has unit conductivity. The left end is zero and right traction is 0.1. The four endpoint values were `0, 0.1, 0.341839915231146, 0.441839915231146`.
- On `[0,1]`, eight length-1/8 segments used `0.8+0.5 sin(4πt)`, forcing 0.5 and zero endpoints. The midpoint was 0.100080095966206. The two reactions summed to −0.5 to rounding precision. Both bar solutions matched every shared endpoint exactly. A small global gradient does not imply equality of every pointwise flux.

## Rectangular solves

The spatial experiment used `L=1.327`, `κ=0.43` and a nonzero affine boundary `b=0.12+0.17x−0.13y`. With `s=0.84 sin(πx/L) sin(2πy)` and `λ=κπ²(L⁻²+4)`, Poisson used `f=λs` and heat started at `b+s`. At each resolution we compared full P1, alternating columns, alternating rows, checkerboard and all neural tiles against independently assembled P1 stiffness and mass matrices. Heat used 32 steps up to 0.125 with five aligned states including the initial field.

Across the 15 layouts and resolutions for each equation, the largest relative nodal differences were 4.93 × 10⁻⁹ for Poisson and 1.72 × 10⁻⁷ for heat. All prescribed nodes matched. The peak normalized projected, full and response defects were 6.50 × 10⁻¹⁶, 4.80 × 10⁻⁹ and 4.14 × 10⁻⁹. In a separate linear Darcy test with tile factors 1, 3 and 12 and two impermeable sides, the relative nodal difference was 2.15 × 10⁻¹¹.

For the all-neural layout, integrate the absolute physical L² error with the degree-eight Duffy rule. The stationary reference is `b+s`. The spatial heat comparison uses the continuous-in-space backward Euler amplitude `(1+λΔt)⁻³²` to hold time discretization fixed.

| Subdivisions | Free P1 | Free NOEM | Poisson error | Order | Heat spatial error | Order |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 225 | 29 | 0.0186480 | — | 0.00298885 | — |
| 32 | 961 | 177 | 0.00474661 | 1.974 | 0.000765236 | 1.966 |
| 64 | 3,969 | 833 | 0.00119203 | 1.993 | 0.000192458 | 1.991 |

On a fixed 16 × 16 mesh, a separate generalized eigensolve gives the exact semidiscrete time evolution to floating-point precision. For 8, 16, 32 and 64 equal steps, the maximum mass-norm errors at the same five output times were 0.0238390, 0.0125269, 0.00642943 and 0.00325815. The corresponding orders were 0.928, 0.962 and 0.981. These are observations on this smooth problem.

**Negative control.** Substituting a zero interior response in two tiles gave a projected residual of 8.36 × 10⁻¹⁷. The normalized full defect was 0.243 and the response defect was 1. The checks failed as intended. No solver automatically replaced the reported field.

## Perforated conduction

The plate experiment used one 32-ray, 24-layer insulated motif in every opening. The temperature was prescribed on the vertical sides, with the remaining boundaries insulated. At each size one trace pair was constant (+1, −1) and five were independent smooth Fourier draws. We alternated solve order. Integrals of squared P1 temperature and gradient differences on the matched triangles were evaluated exactly. Times below are wall-clock medians across the five smooth cases and include mesh construction, assembly, solution, reconstruction, checks and field creation.

| Openings | Free P1 | Free NOEM | Peak relative L² temperature | Peak relative L² gradient | P1 ms | NOEM ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 974 | 206 | 2.56 × 10⁻⁹ | 2.67 × 10⁻⁷ | 7.58 | 10.47 |
| 4 | 3,899 | 827 | 2.17 × 10⁻⁹ | 2.85 × 10⁻⁷ | 22.74 | 18.08 |
| 9 | 8,774 | 1,862 | 2.08 × 10⁻⁹ | 2.85 × 10⁻⁷ | 52.93 | 35.79 |
| 100 | 97,499 | 20,699 | 1.37 × 10⁻⁹ | 2.85 × 10⁻⁷ | 663.33 | 395.81 |

Training labels took 127.1 ms and fitting took 6.65 ms once in the same process, outside the table. The entire ring model is 156,375 bytes. Every neural run evaluated the same 25 layer matrices, independent of hole count. The wall trace was exact. The first plate comparison measured full P1. A separate [cached control](#cached-plate-control) tests how much the local reduction itself contributes.

With the constant traces, a separate P1 solve doubled the resolution including the number of polygon vertices. Relative nodal differences at shared coordinates were 0.002626 for one opening and 0.000701 for nine. Both differences greatly exceed the learned extension error on the matched mesh. This comparison combines geometric and discretization changes.

The [offline example](../../examples/perforated.py) writes a VTK file and a self-contained English triangle viewer. For nine openings the independent export check read 8,872 vertices and 17,280 triangles. The peak difference in heat flux from independent gradient reconstruction was 4.59 × 10⁻¹⁴. Chromium verified five viewport sizes, three field views, probing material and voids, overlays and keyboard interaction.

## Nonlinear Darcy flow

The pressure audit used the unit square, the middle half of each axis for the nonlinear zone and impermeable top and bottom. This scales the article's square by one half. Permeability is `1/(0.1+|p|)` inside and one outside. Two fixed and 16 fresh smooth pairs of pressures on opposite walls exercised positive and signed values on a 32 × 32 mesh. The four central NOEs saved 196 unknowns. One stationary network evaluation supplied their basis across all Newton steps.

- Maximum relative nodal difference against matched potential-based P1 was 5.65 × 10⁻¹¹. The largest projected defect was 2.38 × 10⁻¹³ and full defect 2.94 × 10⁻¹¹. Three to seven accepted Newton updates were needed. The smallest accepted damping factor was 0.5.
- Independent physical triangle assembly gave a largest absolute unprescribed row of 8.23 × 10⁻¹⁰. The absolute net flux divided by the greater of one and the larger wall flux magnitude peaked at 9.40 × 10⁻¹⁴. Prescribed pressures matched exactly.
- The [Kirchhoff representation](../architecture/noem.md#nonlinear-darcy-flow) is a discretization choice. For a smooth positive test, a separate Picard solve used pressure shape functions and evaluated permeability at triangle centroids. Relative nodal differences from that formulation at 32, 64 and 96 subdivisions fell from 2.77 × 10⁻⁶ to 7.32 × 10⁻⁷ and 3.32 × 10⁻⁷. The corresponding Picard iteration counts were 8, 7 and 7. Neither method supplies an exact continuum pressure field.

## Workbench input limits

The worker exercise used 44 physical and grid configurations, each with a full P1 control, every tile learned and alternating learned columns. It covered width endpoints, signed forcing or pressure, permeability contrast, per-side conditions, high outward heat fluxes and up to 256 time steps. Each response had a passing runtime check and unverified reference status. The comparisons below were computed separately.

| Equation | Solves | Largest relative nodal gap | Largest absolute nodal gap | Peak projected | Peak full | Peak response |
|---|---:|---:|---:|---:|---:|---:|
| Poisson | 54 | 1.70 × 10⁻⁸ | 4.35 × 10⁻⁷ | 3.03 × 10⁻¹³ | 1.88 × 10⁻⁹ | 3.46 × 10⁻⁹ |
| Heat | 54 | 3.17 × 10⁻⁶ | 3.57 × 10⁻⁵ | 8.09 × 10⁻¹⁶ | 9.99 × 10⁻⁹ | 2.33 × 10⁻⁹ |
| Darcy | 24 | 4.57 × 10⁻¹⁰ | 8.27 × 10⁻⁹ | 1.41 × 10⁻¹⁵ | 1.97 × 10⁻¹¹ | 3.46 × 10⁻⁹ |

During development, a pure-flux heat trajectory accumulated a 6.27 × 10⁻⁶ integral discrepancy. A [scalar constraint](../architecture/noem.md#boundary-conditions-and-time-integration) based on prescribed data reduced the worst cumulative deviation to 1.78 × 10⁻¹⁵. The peak *one-step* trial discrepancy from the preceding constrained state was 5.91 × 10⁻⁸. The earlier unconstrained trajectory and the successive trials have different starting states. The maximum absolute net Darcy outflow in the workbench exercise was 3.78 × 10⁻⁹.

## Time and memory

The timing tool ran a fresh process pinned to logical CPU 0 per row. A 96 × 96 grid used width 1.327, diffusivity 0.07 and a smooth sine source or initial state. Heat used 64 steps to 0.125 and eight output intervals. Each call assembled and factored again, solved, reconstructed and checked the field. Only heat steps within a call shared a factorization. Problem setup and model read are separate. The first call follows imports. The median and range use the seven subsequent calls. Peak resident memory covers the process including imports, problem and output data. Browser, serialization and process startup times are outside these observations.

| Problem | Layout | Free | Setup ms | Model ms | First ms | Warm median ms | Warm range ms | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Poisson | Full P1 | 9,025 | 17.26 | 0 | 49.85 | 32.66 | 30.23–43.97 | 80.16 |
| Poisson | Exact condensation | 1,969 | 7.73 | 0 | 32.91 | 24.90 | 21.41–30.18 | 77.62 |
| Poisson | Checkerboard | 5,497 | 7.57 | 6.22 | 36.84 | 35.52 | 32.31–37.07 | 82.85 |
| Poisson | All NOEs | 1,969 | 9.00 | 7.65 | 32.81 | 26.31 | 25.75–40.68 | 83.78 |
| Heat | Full P1 | 9,025 | 10.60 | 0 | 131.83 | 130.92 | 120.80–148.20 | 84.40 |
| Heat | Exact condensation | 1,969 | 8.28 | 0 | 81.84 | 83.34 | 75.82–86.75 | 80.91 |
| Heat | Checkerboard | 5,497 | 8.36 | 7.02 | 114.99 | 117.88 | 106.70–129.56 | 85.98 |
| Heat | All NOEs | 1,969 | 8.09 | 7.73 | 87.72 | 88.83 | 77.13–93.63 | 85.42 |

The exact comparator solves the 49-row interior problem for all response columns once per distinct parameter pair. It uses the same assembly and diagnostics. Only the timing tool contains that comparator. In the all-neural runs, median response evaluation, factorization, reconstruction and checks respectively cost 0.79, 12.19, 0.12 and 0.45 ms for Poisson, and 0.88, 12.25, 4.22 and 20.12 ms for heat. Stage medians do not sum to the end-to-end median. The JSON includes every warm sample and median stage.

### Reuse cost

Local preparation of the 3,230,725-byte patch model, including its checks, took 6.579 s from the checkout and 7.085 s in a separate launcher run. Reuse an existing model to avoid training. For `N` identical calls in one process with shared problem data, estimate time per call as `(fit + read + first + (N−1) × warm median) / N`. This illustrative estimate excludes problem setup and includes one checkout fit for learned layouts. At 100 calls the all-neural estimates are 92.2 ms for Poisson and 154.7 ms for heat. At 1,000 calls they become 32.9 and 95.4 ms. Exact condensation remains cheaper in this estimate. Measured variability, caching, batching and data changes can change the ranking. The warm comparison does not fix a universal break-even count.

### Cached plate control

After the first measurements, a supplemental control tested this fixed, linear geometry with a cached solution map. It used the original weights and a new deterministic wall sequence. The first call used the two constant temperatures. Eight subsequent smooth wall pairs rotated the four routes through every timing position twice. Each call rebuilt the global mesh and system. Only the local responses were cached across calls. All 72 solves ran in the same process on logical CPU 0.

| Openings | Full P1 ms | Cached exact ms | Cached NOEM ms | NOEM evaluated each call ms |
|---:|---:|---:|---:|---:|
| 1 | 7.25 | 7.42 | 7.65 | 8.57 |
| 100 | 639.97 | 389.76 | 377.99 | 398.02 |

Medians exclude the first call. Preparing the exact response by sparse factorization and 32 right-hand sides took 6.04 ms once. Loading the learned model took 0.41 ms and preparing its cache took 1.72 ms, in addition to the earlier training cost. The exact reduced control differed from full P1 by at most 8.57 × 10⁻¹⁴ in relative nodal norm. Cached and reevaluated neural solutions were byte-identical in all 18 pairs.

For 100 holes the eight-call ranges were 363–424 ms for cached exact and 345–436 ms for cached NOEM. The ranges overlap. The strongest conclusion is the benefit of reusing a local reduction on this problem. A speed advantage specific to learning remains unestablished. A useful next test would vary the geometry within a declared family and compare with recomputing or interpolating exact local responses, with separate training and held-out shapes.
