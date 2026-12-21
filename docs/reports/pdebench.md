# PDEBench toolbox verification

Development version 0.3.0.dev0, 16 December 2026 in Asia/Shanghai. The [catalogue](../pdebench.md) describes the equations and inputs. The [numerical design](../architecture/overview.md) gives the forms, transforms and constraints. The [task card](../tasks/pdebench.md) records the scope and limits of this check.

## Claims and controls

The [upstream download index](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_download/pdebench_data_urls.csv) is pinned at commit `4ff3e3a4aa1561721b5571fa3a048a0a463e0568` and Git blob `3332b679127a6db3059243983a237332273483e7`. The independent catalogue test checks digests of the sorted family and filename pairs and the complete published paths. It counts 375 files, 11 families, 85 physical configurations, 57 training files, 41 test files and 277 files with unspecified split. Incompressible flow has 274 shards. Its missing index 49 stays absent.

A preset selects settings, including the geometry, boundary, coefficients, time scale and initial profile. Generated runs use local realizations. A successful trajectory must have the expected components and final time, finite values and positive gas density, gas pressure and water depth where applicable. Execution success grants no accuracy certificate.

Validation uses four separate controls.

- **Analytic solutions** measure discretization error in physical space.
- **Matched CG** measures how a numerical or learned approximation differs from continuous P1 on the same input. A NOEM control uses the identical refined complex and prolongation. It includes the two private vertices per selected simplex in the global system.
- **Independent generated inputs** measure each frozen Fourier operator's disagreement with CG. They exclude the input frame from transient errors.
- **Published training snapshots** measure a difference from one stored realization. The comparisons combine interpolation, mesh, numerical and data-generation effects. This exercise produces no official leaderboard score. No test file, production evaluation label or sealed research field was used.

## Execution matrix

The [verification driver](../../scripts/verify_presets.py) records one JSON object per job. Each check crosses the problem list with both mesh types and the four method names. Each NOEM run separately executes the unreduced CG control. Control runs are excluded from the job totals. A completion check verifies unique (filename, mesh, method) triples against the expected Cartesian product, physical end times, fields, observation counts and finite ranges. The [machine-readable results](pdebench-metrics.json) separate each matrix, the field measurements and the fitted model identities.

| Input | Resolution per axis | Observations | NOEM selection | Job count |
| --- | --- | --- | --- | ---: |
| Generated from all 375 filenames | 24 in 1D, 6 in 2D, 4 in 3D | 5 | Every third cell | 3,000 |
| One preset per distinct physics key | Workbench defaults | 11 | All cells | 680 |
| Sample zero from 61 HDF5 files | 32 in 1D, 8 in 2D, 4 in 3D | 3 | Every fourth cell | 488 |

All **4,168 jobs completed**. There were no missing or duplicated combinations and no execution failures. The maximum transient step counts were 11,087, 23,400 and 20,480 respectively. Across the three matrices the 1,042 NOEM comparisons had maximum absolute differences of 3.14 × 10⁻⁸, 1.51 × 10⁻⁷ and 4.16 × 10⁻⁹ respectively. These comparisons concern discrete numerical agreement only.

Steady flow always has one observation. The first matrix assigns seed 10001 plus the zero-based catalogue position. The second uses seed zero. Both use the full duration, a default step budget of 50,000 and mesh seed zero. A repeated file configuration still has a separate case in the first matrix. The 274 incompressible shards account for most of those cases. The second matrix prevents shard count from obscuring other physical configurations. Neither sampling scheme estimates the probability of success for arbitrary coefficients or inputs.

For the generated filename matrix there were 750 matched NOEM controls with 2,614 component differences. The largest absolute space-time L² difference was 3.14 × 10⁻⁸, in the pressure of `KH_M01_dk10_Re1e3.hdf5`. The corresponding CG norm was 134.20. Both `Sod6.hdf5` velocity controls had norms below 10⁻⁸. A difference of 1.22 × 10⁻¹¹ over a CG norm of 1.51 × 10⁻¹⁵ yields a ratio above 8,000. The data preserve these ratios and report the maximum for norms over 10⁻⁸ separately. The absolute discrepancy is more meaningful near zero.

### Projected transient inputs

The [optional initial projection](../architecture/overview.md#archive-transfer) has a separate check. All 56 transient files among the 61 non-test inputs were used with `--project-input`. Both meshes and all four methods completed for all **448 additional jobs**. The longest trajectory used 20,480 steps. The largest absolute L² difference from the matched CG control among 112 additional NOEM cases was 5.16 × 10⁻⁹. Together with the three matrices above this gives 4,616 successful jobs with unique keys including the input mode. The same source fields and weights were used throughout.

Take the periodic signal cos(16πx) along the first coordinate in each dimension. Eight intervals in each direction cannot resolve it. A cell-centered file has 64 samples along each axis. The table gives the RMS over all physical vertices after transfer to eight intervals per axis, with mesh seed 12. The desired mean is zero. An arithmetic average of the resulting nodal values alone would miss spurious spatial variation, so the table reports RMS.

| Dimension | Point interpolation, structured | Lumped P1, structured | Point interpolation, unstructured | Lumped P1, unstructured |
| --- | ---: | ---: | ---: | ---: |
| 1D | 0.92388 | < 10⁻¹⁵ | 0.65665 | 0.01933 |
| 2D | 0.92388 | < 10⁻¹⁵ | 0.79852 | 0.05250 |
| 3D | 0.92388 | < 10⁻¹⁵ | 0.81136 | 0.16410 |

Constant inputs were preserved in this calculation. The absolute integral under the unstructured finite element mass was at most 3.65 × 10⁻⁵ after projection. The projection preserves the integral with the discrete file quadrature. The tests also check nonuniform axes, cell-interface samples, conserved gas variables, strictly positive pressures and explicit rejection of unsupported vertices.

## Analytic refinement

For periodic unit-speed transport the input is sin(2πx) and T = 0.25. Seven-point Gauss quadrature integrates the squared error per interval. Resolutions are 16, 32, 64 and 128. For zero-boundary Darcy flow with coefficient one and source one, a 101-term odd sine series supplies the independent solution. Three symmetric points per triangle estimate the squared error. The square uses 4, 8, 16 and 32 intervals per axis. The mesh seed is 4. In these tests NOEM selects all coarse cells.

| Problem | Mesh | CG | DG | NOEM |
| --- | --- | ---: | ---: | ---: |
| Advection | Structured | 2.000 | 2.011 | 2.001 |
| Advection | Unstructured | 2.064 | 2.059 | 2.095 |
| Darcy | Structured | 1.990 | 1.926 | 1.990 |
| Darcy | Unstructured | 2.009 | 1.937 | 2.011 |

Each entry is log₂ of the ratio of the two finest absolute spatial L² errors. These smooth problems show approximately second-order spatial convergence. The table gives no order estimate for shocks or heterogeneous coefficients.

### Compressible flow

A first implementation strongly damped smooth waves. The review replaced uniform periodic graph damping with selective dissipation, a two-stage update and a conservative positivity check. An additional check of the [generator's directional fluxes](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_gen/data_gen_NLE/CompressibleFluid/CFD_multi_Hydra.py#L416-L573) identified the density weighting of its kinematic viscosity. The implementation uses this convention throughout compressible flow. Independent weak-moment tests check the momentum and energy terms, including nonuniform density. The model inputs and outputs also respect density and pressure unit scaling.

For all three waves T = 0.25. Initial pressure is one. The 1D density is 1 + 0.25 sin(πx) on [−1,1] at unit velocity. In 2D the velocity is (sin(2πy),0) and viscosity vanishes. In 3D the transverse components (sin(2πz),cos(2πz)) decay by exp(−0.01 (2π)² t) and pressure rises uniformly. Density in 2D and 3D is one. The 54 runs use seed 19 for mesh geometry. NOEM replaces every fourth coarse simplex. Symmetric degree-two simplex quadrature estimates the relative spatial L² difference of the density perturbation or first velocity component.

| Wave and intervals per axis | Mesh | CG | DG | NOEM |
| --- | --- | ---: | ---: | ---: |
| Moving contact, 64 | Structured | 0.0017 | 0.0009 | 0.0056 |
| Moving contact, 64 | Unstructured | 0.0065 | 0.0011 | 0.0081 |
| Stationary shear, 24 | Structured | 0.0122 | 0.0081 | 0.0127 |
| Stationary shear, 24 | Unstructured | 0.0208 | 0.0099 | 0.0200 |
| Rotating shear, 6 | Structured | 0.2669 | 0.2416 | 0.2589 |
| Rotating shear, 6 | Unstructured | 0.2700 | 0.2481 | 0.2621 |

Across all levels, the largest absolute drift of integrated mass, momentum or total energy was 9.80 × 10⁻¹⁴ or less. Before the periodic revision, the 24-interval structured stationary shear gave about 0.360 for CG and 0.187 for DG. The 3D example still has substantial error at six intervals per axis. A fine reference or a refinement study is important for quantitative use.

### Six further dynamics checks

The [smooth dynamics script](../../scripts/check_dynamics.py) covers the other six families. Each row gives the largest final relative L² error among the listed fields on either mesh at the finest level. All measured components decreased at each refinement. The 1D runs use 16, 32, 64 and 128 intervals. The 2D runs use 6, 12 and 24. Time steps are at most $T/(4n)$, with $n$ intervals per axis. The mesh seed is 12. NOEM selects every fourth cell. Spatial quadrature follows the advection and Darcy tests above.

| Control and observed component | CG | DG | NOEM |
| --- | ---: | ---: | ---: |
| Viscous Burgers, u | 0.00706 | 0.00704 | 0.00587 |
| Sorption, concentration | 0.0000652 | 0.0000652 | 0.0000650 |
| Scalar reaction, derivative of u | 0.00257 | 0.00258 | 0.00248 |
| FitzHugh–Nagumo, derivatives of u and v | 0.01306 | 0.01272 | 0.01323 |
| Shallow water, h − 1 and horizontal velocity | 0.02623 | 0.01297 | 0.02501 |
| Incompressible vortex, both velocities | 0.05647 | 0.07591 | 0.05631 |
| Incompressible vortex, mean-free pressure | 0.16382 | 0.13226 | 0.14709 |

- Viscous Burgers uses the Cole–Hopf solution $u=-2d\partial_x\log(1+0.6e^{-4\pi^2dt}\cos(2\pi x))$ with $d=0.1/\pi$ at $T=0.4$.
- Sorption uses $n_f=1$ so the storage factor $R$ is constant. The mode $0.3 e^{-D k^2t/R}\sin(k x)$, with $k=3\pi/4$ and $D=1/k$, satisfies the homogeneous Robin condition. Add it to the steady solution $1-x/(1+D)$ and integrate to $T=1$.
- For both reaction problems, paired nonlinear solves with initial perturbations of opposite sign estimate the directional derivative at amplitude zero. The amplitude is $10^{-4}$. The 1D reference is a decaying sine multiplied by the logistic flow derivative about the initial fraction 0.3, evaluated at $T=0.08$. The 2D reference uses a Neumann cosine mode times the exact 2 × 2 linearized matrix exponential at zero with $k=0$ and $T=0.5$. These tests check the local dynamics. They do not measure error for large, discontinuous initial conditions.
- A smooth shallow-water simple wave propagates on the periodic unit square with $g=1$, $c=\sqrt h$ and $v_x=2(c-1)$. The characteristic starting at $a$ reaches $x=a+(3c-2)t$ with $c=1+0.12\sin(2\pi a)$. At $T=0.125$ the inverse is single-valued.
- The periodic Taylor–Green vortex with viscosity 0.01 has velocity decay factor $\exp(-8\pi^2\nu t)$ and $T=0.1$. Its pressure is $(\cos(4\pi x)+\cos(4\pi y))\exp(-16\pi^2\nu t)/4$ up to an additive constant. The check removes the quadrature mean of each pressure. A separate no-slip pressure test applies a constant body force times tracer 0.75. Its equilibrium has zero velocity and pressure gradient (0.75, −0.375). It checks the pressure sign, tracer factor and additive gauge.

### Flow stabilization and wet discontinuities

With the original graph viscosity, the same smooth test at 24 intervals gave worst relative differences of 0.14665 for shallow water and 0.15416 for vortex velocity. The shallow-water update now uses the same conservative stages as periodic gas. The incompressible update uses directional transport rates with an allowance for physical diffusion. A trial that reduced interior graph dissipation by a constant factor of four was stopped during an inviscid DG run because the time step collapsed. A directional variant with the original implicit filter had a small tracer overshoot. Both were discarded.

The final long-run check covered 36 shallow-water and 36 incompressible cases, on both mesh types with all three spatial discretizations. The radial dam experiments used heights of two and ten, with open, reflecting and periodic boundaries. All stored depths stayed positive, with minimum 0.44646. The largest absolute mass change for the closed and periodic boxes was 2.28 × 10⁻¹³ or less. The flow tests included zero viscosity, no-slip and periodic boundaries, speeds from 0.4 to 1.3 and a duration of five. The passive tracer stayed in the initial range at all saved frames. The largest recorded weak-divergence residual was below 5.46 × 10⁻¹⁰.

The separate wet dam problem uses a closed 1 × 0.2 rectangle, left and right depths two and one, discontinuity at x = 0.5, zero initial velocity and unit gravity. Matching a rarefaction and a shock gives an independent reference at T = 0.15. Triangles use three-point quadrature. The mean absolute height and velocity differences decrease over 15, 31 and 63 longitudinal intervals. At 63 intervals, the larger height difference across mesh types was 0.01899 for CG, 0.01026 for DG and 0.01789 for NOEM. The largest absolute mass change across all 18 cases was below 4.45 × 10⁻¹⁶. DG can overshoot near a discontinuity even when depth remains positive. Across the 18 final fields, the observed extrema were 0.95747 and 2.01881.

## Larger flow operators

The [assembly comparison](../../scripts/compare_assembly.py) checks the [cached cell operators and diagonally scaled iteration](../architecture/overview.md#linear-work-on-larger-flows) against cellwise computation and a direct sparse factorization of the same P1 form. It temporarily disables the large-volume optimization in an isolated baseline process. Each row has three paired trials in fresh Linux processes. The order alternates. All CPU libraries use a single thread. Other development runs shared the host. Timings begin after mesh and input preparation and include the local operator fit for NOEM. Resident memory is the per-process peak, including Python. Each entry is a median. The ratio divides the two median times. The final column is the largest absolute field difference over all repeat pairs, saved times, vertices and components.

| Domain | Mesh | Method | Steps | Direct s | Cached s | Ratio | Direct MiB | Cached MiB | Max difference |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D | Structured | CG | 40 | 1.74 | 0.89 | 1.96 | 87.5 | 81.4 | 3.38e-14 |
| 2D | Unstructured | CG | 40 | 1.07 | 0.59 | 1.79 | 83.2 | 80.6 | 2.84e-14 |
| 2D | Structured | NOEM | 40 | 1.33 | 0.83 | 1.60 | 84.4 | 81.8 | 1.95e-14 |
| 2D | Unstructured | NOEM | 80 | 2.95 | 1.65 | 1.79 | 87.9 | 85.2 | 3.55e-14 |
| 3D | Structured | CG | 40 | 8.17 | 2.79 | 2.92 | 161.6 | 109.9 | 2.49e-14 |
| 3D | Unstructured | CG | 40 | 4.47 | 2.41 | 1.86 | 111.7 | 93.7 | 1.60e-14 |
| 3D | Structured | NOEM | 40 | 7.96 | 4.25 | 1.87 | 127.2 | 110.8 | 1.78e-14 |
| 3D | Unstructured | NOEM | 40 | 6.19 | 3.29 | 1.88 | 129.3 | 111.9 | 1.07e-14 |

Generated gas cases use seed 7017, mesh seed 3069, three saved times and every thirteenth cell for NOEM. In table order the coarse resolutions are 64, 48, 48, 48, 16, 12, 13 and 12 per axis. Different rows have different sizes or durations. Only the two implementations within a row use identical inputs. The largest drift in an integrated conserved quantity was below 3.88 × 10⁻¹³. At most nine Jacobi sweeps were required per solve of the linear system. The [raw measurements](pdebench-metrics.json) include individual timings and peak memory in `assembly_comparison`. These short tests measure implementation cost on this host. They establish neither relative efficiency of CG and NOEM nor a general speedup.

## Frozen Fourier operators

The [preparation recipe](../../scripts/prepare_models.py) generates CG input and output pairs at a fixed physical configuration. The [training code](../../src/scientific_solvers/training.py) varies realizations and perturbs fixed profiles. The 85 physics keys require 41,536 generated pairs in total. Neither the published training observations nor the official test data are supervision for these fits.

| Family | Models | Generated pairs |
| --- | ---: | ---: |
| Advection | 8 | 3,200 |
| Burgers | 12 | 9,472 |
| Scalar reaction–diffusion | 20 | 5,248 |
| Diffusion–sorption | 1 | 192 |
| 1D compressible flow | 12 | 3,712 |
| Darcy | 5 | 4,096 |
| FitzHugh–Nagumo | 1 | 1,024 |
| Shallow water | 1 | 1,536 |
| Incompressible flow | 1 | 3,584 |
| 2D compressible flow | 17 | 5,760 |
| 3D compressible flow | 7 | 3,712 |

The main grid uses 48, 12 and 6 intervals per axis in 1D, 2D and 3D. For the 1D and 2D gas families, use the smaller of this count and the interactive default. Each training trajectory has eleven saved times or a single steady output. The optimizer is AdamW with cosine decay, batch size at most 32, four layers, width 24 and 1,800 updates. The default models for shallow water, incompressible flow, 2D and 3D gas have additional mesh groups, width 32 and 2,800 updates. The fitted weights come from CUDA binary32 training. Inference uses the detached NumPy binary64 representation. The package does not contain model or data files.

The [independent operator check](../../scripts/verify_operators.py) uses eight additional seeds per default family and mesh seeds 4501 through 4508. The radial dam has a single fixed initial profile, so it contributes one case per mesh. This gives 162 predictions and 162 separate CG controls. For each channel, sum the squared P1 spatial L² differences over saved output frames and realizations, divide by the corresponding sum for the CG reference and take the square root. Transient input frames are excluded. The steady Darcy output counts once. These numbers concern the eleven defaults. The following section extends the check to all 85 keys. The independent seeds were reserved before the revised fits and the resulting differences have no role in runtime decisions.

| Default | Channel order | Structured | Unstructured |
| --- | --- | --- | --- |
| advection | u | 0.006357 | 0.02009 |
| burgers | u | 0.03546 | 0.03765 |
| 1d_reacdiff | u | 0.003186 | 0.003173 |
| diff_sorp | concentration | 0.002074 | 0.004382 |
| 1d_cfd | density, vx, pressure | 0.07824, 0.6306, 0.08699 | 0.07706, 0.6146, 0.08415 |
| darcy | pressure | 0.0973 | 0.1079 |
| 2d_reacdiff | u, v | 0.1678, 0.2289 | 0.1707, 0.2338 |
| swe | height, vx, vy | 0.00634, 0.06536, 0.06548 | 0.00724, 0.09435, 0.09077 |
| ns_incom | vx, vy, tracer, pressure | 0.1973, 0.1851, 0.2245, 0.7494 | 0.2093, 0.2011, 0.2429, 0.8751 |
| 2d_cfd | density, vx, vy, pressure | 0.05429, 0.5098, 0.4879, 0.07244 | 0.05347, 0.5525, 0.5774, 0.07566 |
| 3d_cfd | density, vx, vy, vz, pressure | 0.0119, 0.2635, 0.2762, 0.3785, 0.01271 | 0.01421, 0.3454, 0.3069, 0.3582, 0.01567 |

On these grids the scalar transport and reaction defaults track their CG controls relatively closely. The largest discrepancies are incompressible pressure and compressible velocities. For example, the incompressible pressure ratios are 0.7494 and 0.8751, even though its velocity ratios are about 0.2. A small density discrepancy does not bound a velocity discrepancy. The two shallow-water rows of measurements use the same fixed radial profile. They assess spatial transfer for that profile only. Use separate control solves and refinement before drawing conclusions about a different mesh or realization.

### Every frozen configuration

Run the same check once per physics key with `--all-presets`, using the first indexed filename for each key. The 67 randomized profiles each contribute eight realizations per mesh kind. The radial dam, seven Sod cases, seven shear cases, four-quadrant shock, vortex and blast give 18 fixed profiles, each checked once per mesh kind. Fixed cases test one input and its representation on two specific meshes. In total **1,108 predictions** have matching independent CG controls. This includes all 162 comparisons above. Every default ratio was reproduced exactly. The check used frozen artifacts throughout. No observation from this check was used for fitting or runtime selection.

The [complete measurements](pdebench-metrics.json) under `neural_all_keys_vs_cg` include every configuration and channel. For each mesh, `l2_rms` and `reference_l2_rms` are the square roots of the mean squared spatial L² norms of the error and the control, respectively. The mean is over the retained frames and realizations. Their ratio equals the reported relative difference. The table gives the largest ratio in each family among rows with a control norm greater than 10⁻⁸. It also names the channel and mesh where that maximum occurred. The cutoff is a reporting convention for two nearly stationary velocity fields. All 388 channel and mesh records are retained.

| Family | Example with highest ratio | Channel | Mesh | Ratio |
| --- | --- | --- | --- | ---: |
| Advection | `1D_Advection_Sols_beta7.0.hdf5` | u | Unstructured | 0.11442 |
| Burgers | `1D_Burgers_Sols_Nu0.001.hdf5` | u | Unstructured | 0.06980 |
| Scalar reaction | `ReacDiff_Nu1.0_Rho1.0.hdf5` | u | Structured | 0.00326 |
| Sorption | `1D_diff-sorp_NA_NA.h5` | concentration | Unstructured | 0.00438 |
| Darcy | `2D_DarcyFlow_beta100.0_Train.hdf5` | pressure | Unstructured | 0.12134 |
| Two-species reaction | `2D_diff-react_NA_NA.h5` | v | Unstructured | 0.23380 |
| Shallow water | `2D_rdb_NA_NA.h5` | vx | Unstructured | 0.09435 |
| Incompressible flow | `ns_incom_inhom_2d_512-0.h5` | pressure | Unstructured | 0.87508 |
| 1D gas | `1D_CFD_Rand_Eta1.e-8_Zeta1.e-8_periodic_Train.hdf5` | vx | Structured | 0.63060 |
| 2D gas | `KH_M01_dk2_Re1e3.hdf5` | vy | Unstructured | 8.22420 |
| 3D gas | `Turb_M01.hdf5` | vy | Structured | 2.96051 |

For `Sod6.hdf5` the two control velocity norms are below 5 × 10⁻¹⁵, with absolute differences of about 0.00095 and 0.0018. Even the other comparisons can have small denominators. For example, the listed shear-flow vertical velocity has a control norm of about 0.00022 and an error of about 0.0018. The 3D blast has a substantial velocity discrepancy even at a larger control scale. The unstructured z velocity error is about 0.83 for a control norm about 0.75. Use a matched CG comparison and check refinement when velocity, pressure or a weak secondary component is important.

## Published observations

The reader accessed sample zero of each of the 57 training files and one file from each unspecified family. Those four were `1D_diff-sorp_NA_NA.h5`, `2D_diff-react_NA_NA.h5`, `2D_rdb_NA_NA.h5` and `ns_incom_inhom_2d_512-0.h5`. Access used read-only HDF5 over cached byte ranges from the URLs in the index. This checks selected samples and paths. It does not certify whole-file checksums or availability of all shards. The data, cache and weights stay outside version control.

For comparisons on training files, the four methods first predict from the same original input. The reader then selects the final stored snapshot. The observed channels are interpolated to the solution's physical vertices, including periodic wrapping. The difference and reference norm use exact P1 element masses. Separate DG traces remain separate. A nonzero reference gives a relative difference. A small reference can exaggerate ratios. NOEM's comparison grid has extra interior vertices.

### Sample-zero comparison with the final training fields

A separate run of [observations.py](../../examples/observations.py) uses 48, 8 and 4 structured intervals per axis in one, two and three dimensions respectively. The temporal settings store five frames for transient problems. NOEM selects every fourth coarse simplex. Each file contributes one relative spatial L² difference per available channel and method. The table gives the median of those ratios across the indicated files. It does not average physically incompatible components or combine meshes. The [machine-readable results](pdebench-metrics.json) also give individual absolute errors and the maximum ratios.

| Family and channel | Files with defined ratio | CG | DG | Neural | NOEM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advection, u | 8 | 0.0011 | 0.0043 | 0.0948 | 0.0046 |
| Burgers, u | 12 | 0.0004 | 0.0004 | 0.0029 | 0.0004 |
| Scalar reaction, u | 16 | 0.0472 | 0.0472 | 0.1035 | 0.0472 |
| Darcy, pressure | 5 | 0.2900 | 0.2664 | 0.3779 | 0.2925 |
| 1D gas, density | 6 | 0.0758 | 0.0440 | 0.1503 | 0.0593 |
| 1D gas, vx | 5 | 0.0205 | 0.0113 | 0.1232 | 0.0069 |
| 1D gas, pressure | 6 | 0.0063 | 0.0053 | 0.0336 | 0.0053 |
| 2D gas, density | 8 | 0.0762 | 0.0764 | 0.0789 | 0.0808 |
| 2D gas, vx | 8 | 0.9965 | 0.9035 | 0.9577 | 1.0100 |
| 2D gas, vy | 8 | 0.9850 | 0.8782 | 0.9043 | 0.9699 |
| 2D gas, pressure | 8 | 0.0322 | 0.0246 | 0.0293 | 0.0445 |
| 3D gas, density | 2 | 0.0542 | 0.0637 | 0.0741 | 0.0566 |
| 3D gas, vx | 2 | 1.0975 | 1.2001 | 1.1201 | 1.0912 |
| 3D gas, vy | 2 | 1.1547 | 1.3780 | 1.1682 | 1.1500 |
| 3D gas, vz | 2 | 0.8054 | 0.8779 | 0.8217 | 0.8018 |
| 3D gas, pressure | 2 | 0.0921 | 0.1013 | 0.1009 | 0.0962 |

The velocity of `Sod6.hdf5` has zero reference norm. Its absolute differences were 5.75 × 10⁻¹⁶, 4.45 × 10⁻¹⁶, 4.89 × 10⁻⁵ and 1.67 × 10⁻¹¹ in the table's column order. Its undefined ratios stay null. Several 2D and 3D velocity differences on these coarse meshes are comparable to or larger than the norm of the target itself. These meshes are unsuitable for quantitative velocity prediction on those samples. A small pressure difference does not resolve that limitation.

### Original file grid

A second evaluation uses every stored spatial point of the same final observations. This time, evaluate each saved prediction on the archive grid. For each coordinate, locate all incident simplices by their physical bounding boxes and barycentric coordinates. Use the arithmetic mean of incident DG traces at shared points. The mesh remains unchanged. Each file coordinate has equal weight. For each component the relative difference is the root mean square error divided by the RMS of the original observed values. A zero denominator gives a null ratio. The individual records include the grid dimensions, RMSE, RMS and ratio. Comparing [both measurements](pdebench-metrics.json) distinguishes variation over the archive grid from agreement at mesh vertices.

The 57 evaluations reused exactly the same input and target byte ranges with network access disabled in the reader. All 228 forward predictions reproduced the prior mesh comparisons exactly. The table gives medians of the new per-file ratios. The undefined `Sod6.hdf5` velocity ratio is excluded.

| Family and channel | Files with defined ratio | CG | DG | Neural | NOEM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Advection, u | 8 | 0.0018 | 0.0055 | 0.0949 | 0.0056 |
| Burgers, u | 12 | 0.0004 | 0.0004 | 0.0029 | 0.0004 |
| Scalar reaction, u | 16 | 0.0472 | 0.0472 | 0.1035 | 0.0472 |
| Darcy, pressure | 5 | 0.3172 | 0.2937 | 0.4025 | 0.3164 |
| 1D gas, density | 6 | 0.0806 | 0.0521 | 0.1538 | 0.0638 |
| 1D gas, vx | 5 | 0.0205 | 0.0113 | 0.1233 | 0.0069 |
| 1D gas, pressure | 6 | 0.0063 | 0.0053 | 0.0336 | 0.0053 |
| 2D gas, density | 8 | 0.1043 | 0.1021 | 0.1055 | 0.1051 |
| 2D gas, vx | 8 | 1.0015 | 0.9204 | 0.9730 | 1.0099 |
| 2D gas, vy | 8 | 0.9945 | 0.9260 | 0.9166 | 0.9845 |
| 2D gas, pressure | 8 | 0.0426 | 0.0338 | 0.0403 | 0.0493 |
| 3D gas, density | 2 | 0.0946 | 0.1010 | 0.1094 | 0.0950 |
| 3D gas, vx | 2 | 1.0333 | 1.0693 | 1.0386 | 1.0331 |
| 3D gas, vy | 2 | 1.0703 | 1.1546 | 1.0727 | 1.0682 |
| 3D gas, vz | 2 | 0.8434 | 0.8733 | 0.8419 | 0.8416 |
| 3D gas, pressure | 2 | 0.1568 | 0.1613 | 0.1638 | 0.1566 |

The 3D pressure differences are larger at the source coordinates for all four methods. The CG median changes from 0.0921 on solver elements to 0.1568 on the original grids. The latter grids have 64³ and 128³ samples, while the prediction uses only four intervals per axis. In a separate constructed test a zero field agrees exactly at all three vertices of a two-cell mesh, yet misses both extrema between vertices. Its original-grid relative error is one. The workbench therefore displays the archive measurement first and allows the mesh integral to be inspected independently.

### Effect of the initial transfer on the archive measurements

Repeat the 52 transient training files with exactly the same mesh and target frames, enabling only the lumped initial projection. This gives another 208 forward predictions. The table gives selected medians on the original archive grids. The [complete results](pdebench-metrics.json) include every channel and case in `sample_zero_projected_inputs`. No target measurement selects the transfer for any solve.

| Channel | CG | DG | Neural | NOEM |
| --- | ---: | ---: | ---: | ---: |
| Advection, u | 0.0028 | 0.0066 | 0.0929 | 0.0066 |
| 1D gas, vx | 0.0233 | 0.0182 | 0.1152 | 0.0338 |
| 2D gas, vx | 0.9522 | 0.8287 | 0.9745 | 0.9437 |
| 2D gas, vy | 0.9954 | 0.9071 | 0.9721 | 0.9863 |
| 3D gas, vx | 0.9994 | 1.0024 | 1.0198 | 0.9992 |
| 3D gas, vy | 0.9996 | 1.0000 | 1.0164 | 0.9999 |
| 3D gas, vz | 0.8342 | 0.8374 | 0.8420 | 0.8343 |

For 2D DG the median x velocity difference decreased from 0.9204 to 0.8287. For 1D NOEM it increased from 0.0069 to 0.0338. A smoother initial state can remove spurious oscillations and also erase genuine information. Several projected 3D velocity ratios are near one. Reducing aliasing does not reconstruct the unresolved motion.

### Velocity under refinement

Take sample zero of `2D_CFD_Rand_M0.1_Eta0.01_Zeta0.01_periodic_128_Train.hdf5` and `3D_CFD_Rand_M1.0_Eta1e-08_Zeta1e-08_periodic_Train.hdf5`. Both use a unit periodic domain and 128 cell centers per axis. Compare the input represented on the mesh with the original input, then the continuous P1 prediction with the final observation at T = 1. Use the same file grid and equal weights for each comparison. The first check needs no target or solver. The second uses five saved times and the automatic time step on structured simplices. Each entry gives the relative RMS differences in x, y and, where applicable, z.

| Case | Intervals per axis | Transfer | Steps | At initialization | At final time |
| --- | ---: | --- | ---: | --- | --- |
| 2D | 8 | Nodal | 320 | 0.6150, 0.6075 | 1.1715, 1.1468 |
| 2D | 16 | Nodal | 640 | 0.2134, 0.2076 | 0.6495, 0.6019 |
| 2D | 32 | Nodal | 1,280 | 0.0618, 0.0607 | 0.5497, 0.5795 |
| 2D | 64 | Nodal | 5,120 | 0.0201, 0.0198 | 0.2340, 0.2268 |
| 2D | 128 | Nodal | 10,240 | 0.0099, 0.0098 | 0.0793, 0.0796 |
| 3D | 4 | Nodal | 291 | 1.0431, 1.0464, 1.0321 | 1.0118, 1.1382, 0.6706 |
| 3D | 8 | Nodal | 643 | 0.6752, 0.6449, 0.6703 | 0.9979, 1.0004, 0.6740 |
| 3D | 12 | Nodal | 680 | 0.4095, 0.3990, 0.4094 | 1.0382, 1.0353, 0.6980 |
| 3D | 16 | Nodal | 1,291 | 0.2640, 0.2588, 0.2659 | 1.2980, 1.2261, 0.8606 |
| 3D | 24 | Nodal | 1,685 | 0.1294, 0.1276, 0.1311 | 1.3120, 1.4015, 0.8048 |
| 3D | 32 | Nodal | 2,617 | 0.0802, 0.0792, 0.0814 | 1.4125, 1.5000, 0.8871 |
| 3D | 4 | Lumped P1 | 227 | 0.9612, 0.9385, 0.9579 | 0.9973, 0.9987, 0.6661 |
| 3D | 8 | Lumped P1 | 640 | 0.7571, 0.7247, 0.7571 | 0.9936, 1.0102, 0.6735 |
| 3D | 12 | Lumped P1 | 681 | 0.5436, 0.5245, 0.5446 | 1.0437, 1.0384, 0.7024 |
| 3D | 16 | Lumped P1 | 1,291 | 0.3890, 0.3779, 0.3934 | 1.2973, 1.2248, 0.8561 |
| 3D | 24 | Lumped P1 | 1,695 | 0.2118, 0.2077, 0.2168 | 1.3053, 1.4051, 0.7998 |
| 3D | 32 | Lumped P1 | 2,620 | 0.1339, 0.1319, 0.1377 | 1.4112, 1.5085, 0.8844 |

The two denominators differ. At 128 intervals in 2D the x velocity RMSE changes from 0.002855 at initialization to 0.002449 at the last frame. Its reference RMS falls from 0.287201 to 0.030878. The relative difference increases despite a decrease in absolute difference. The final relative density and pressure differences are 0.0153 and 0.0012.

At 32 intervals in 3D the x velocity RMSE changes from 0.1958 to 0.4192 while the reference RMS falls from 2.4410 to 0.2968. The 196,608 tetrahedra resolve the initial velocity more closely than the coarser grids. The final velocity comparisons show no convergence to the archive field over this sequence. Both transfers leave large differences. One high-Mach case cannot isolate the effects of resolution, numerical dissipation and time evolution. Use a matched physical control before interpreting a three-dimensional velocity field.

The [machine-readable results](pdebench-metrics.json) include both evaluation grids in `observations_cg_refinement`. The 30 separate `input_transfers` also include both transfers at all five 2D resolutions and both unstructured meshes at 8 and 16 intervals in each dimension. To reproduce them, use the [local file commands](../COMMANDS.md#operator-preparation-and-verification) for the full trajectories and `measure_transfer` in the [input guide](../pdebench.md#transferring-fine-initial-data) with sample zero, mesh seed zero, each resolution and each projection setting.

### Discrepancies requiring care

- For `ReacDiff_Nu0.5_Rho1.0.hdf5`, increasing the 1D grid from 48 to 768 and reducing the step from 1/40 to 1/10240 leaves a large difference. Uniform logistic and two-species kinetic tests exercise reaction terms independently.
- For `2D_DarcyFlow_beta0.01_Train.hdf5`, refining CG from 8 to 128 intervals reduces the relative pressure difference from 0.891 to 0.861. The five Darcy files have exactly the same 128 × 128 coefficient values for sample zero. In order of increasing β = 0.01, 0.1, 1, 10 and 100, the observed mean pressure divided by β is 1.8450, 0.4270, 0.2855, 0.2708 and 0.2697. The steady zero-boundary equation is linear in β. A fixed-input regression checks that property for CG, DG and NOEM.

The upstream [scalar reaction report](https://github.com/pdebench/PDEBench/issues/94) and [Darcy report](https://github.com/pdebench/PDEBench/issues/102) discuss related concerns. They do not establish the causes of the measured differences. The implementation retains the stated mathematical equations. No per-file correction uses the observed targets.

### An independent bound for scalar reaction

The [scalar generator](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_gen/data_gen_NLE/ReactionDiffusionEq/reaction_diffusion_multi_solution_Hydra.py) motivates the periodic equation $u_t=\nu u_{xx}+\rho u(1-u)$ on an interval of length $L=1$. Assume that the 1,024 uniformly spaced values in frame zero specify a periodic piecewise linear initial field in $[0,1]$. Treat the final array as uniform point samples at $T=1$. These assumptions make it possible to test the reported mean without running any of the four solvers.

Write $m=\overline u$, $V=\overline{(u-m)^2}$ for the spatial mean and variance. The maximum principle preserves the range. If $m_0=m(0)>0$, comparison with the homogeneous logistic solution gives

```math
m'=\rho[m(1-m)-V]\geq 0,\qquad
m_0\leq m(t)\leq M(t)=\frac{1}{1+[(1-m_0)/m_0]e^{-\rho t}}.
```

Periodic Poincaré and the upper derivative bound $\rho$ of the reaction on $[0,1]$ give $V'\leq-\kappa V$, with $\kappa=2[\nu(2\pi/L)^2-\rho]>0$ for the 16 files. For $E=M-m$ and $a=\rho m_0$,

```math
E'=\rho(1-M-m)E+\rho V
\leq ((\log M)'-a)E+\rho V_0e^{-\kappa t}.
```

Divide by $M$ and integrate. With indices taken modulo $N$ and $z_i=u_i(0)-m_0$, the initial variance integrates the piecewise linear interpolant exactly.

```math
\begin{aligned}
0\leq E(t)&\leq \rho V_0 M(t)\left[F(\kappa)+\frac{1-m_0}{m_0}F(\kappa+\rho)\right],\\
V_0&=\frac{1}{3N}\sum_i (2 z_i^2+z_i z_{i+1}),\\
F(b)&=\int_0^t e^{-a(t-s)-bs}\,ds
=\begin{cases}(e^{-at}-e^{-bt})/(b-a)& b\ne a,\\ t e^{-at}& b=a.\end{cases}
\end{aligned}
```

The point-sample mean can differ from $m$ by at most $h\sqrt{\overline{u_x^2}}$ for spacing $h=L/N$, by integrating the difference from a point on each interval. The differentiated PDE for $u_x$ has a zero-mean solution and a reaction coefficient bounded above by $\rho$. The same Poincaré estimate bounds this allowance by $\sqrt{N^{-1}\sum_i(z_{i+1}-z_i)^2}\,e^{-\kappa t/2}$. The check expands both ends of the interval by this allowance. The zero-mean initial case has solution zero.

For every one of the 16 training files, the sample-zero final mean was below the lower bound. The gaps range from 0.008298 to 0.226832. For $\nu=0.5,\rho=1$, the initial mean was 0.500488, the predicted interval was [0.728484, 0.731442] and the stored final mean was 0.516897. This conditional continuum calculation does not identify a cause in the upstream code or account for undocumented preprocessing. See [check_observations.py](../../scripts/check_observations.py) for the numerical evaluation.

## Shock and contact profiles

The seven [Sod initial profiles](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_gen/data_gen_NLE/utils.py) have a useful inviscid limit. The [offline check](../../scripts/check_shocks.py) solves the two pressure curves of the [Euler Riemann problem](https://www.clawpack.org/riemann_book/html/Euler.html) at γ = 5/3. It reconstructs shocks, contacts and expansion fans at the end time of each preset. No active front has left the interval. Integrating mass, momentum and energy gives the initial totals plus the boundary fluxes. The largest reference balance defect was 1.14 × 10⁻¹⁴ or less, scaled by one plus the absolute initial total and the sum of absolute time-integrated fluxes.

All four forward calculations retain the preset viscosities of 10⁻⁸ and receive no analytic data. This measures a difference from the limiting profile, which includes the effect of this small viscosity. Use both mesh types, mesh seed 65, eleven frames and every fourth cell for NOEM. Split the final P1 fields at all mesh vertices, wave fronts and fan edges. In each piece the squared errors have degree at most ten. Six-point Gauss quadrature integrates these polynomials exactly up to rounding. All 168 runs had positive density and pressure at the saved frames. Their minima were 0.02049 and 0.003527 respectively.

Each entry gives the larger final relative density RMS across the two meshes, in order of 48 → 96 → 192 coarse intervals. The [full results](pdebench-metrics.json) include absolute and reference norms for all three fields.

| Profile | Continuous P1 | Discontinuous P1 | Fourier operator | NOEM |
| --- | --- | --- | --- | --- |
| Sod 1 | 0.1027 → 0.0880 → 0.0720 | 0.0892 → 0.0733 → 0.0586 | 0.0999 → 0.0945 → 0.0965 | 0.0983 → 0.0810 → 0.0658 |
| Sod 2 | 0.1035 → 0.0626 → 0.0381 | 0.0812 → 0.0488 → 0.0307 | 0.1030 → 0.0973 → 0.0957 | 0.0983 → 0.0615 → 0.0379 |
| Sod 3 | 0.4195 → 0.3596 → 0.2985 | 0.3692 → 0.2960 → 0.2387 | 0.4120 → 0.4088 → 0.4070 | 0.3969 → 0.3378 → 0.2803 |
| Sod 4 | 0.2439 → 0.1830 → 0.1325 | 0.1981 → 0.1412 → 0.1018 | 0.2520 → 0.2474 → 0.2492 | 0.2415 → 0.1644 → 0.1220 |
| Sod 5 | 0.4217 → 0.3344 → 0.2770 | 0.3671 → 0.2632 → 0.2198 | 0.4155 → 0.4113 → 0.4118 | 0.4071 → 0.2977 → 0.2508 |
| Sod 6 | 0.0634 → 0.0533 → 0.0448 | 0.0535 → 0.0451 → 0.0378 | 0.0652 → 0.0648 → 0.0646 | 0.0573 → 0.0484 → 0.0406 |
| Sod 7 | 0.0629 → 0.0528 → 0.0442 | 0.0531 → 0.0445 → 0.0372 | 0.0631 → 0.0623 → 0.0619 | 0.0564 → 0.0479 → 0.0401 |

For the three methods with assembled equations, the maximum across the two meshes decreases at each density refinement for all seven profiles. The frozen operator retains substantial density differences on Sod 3 and 5 even as the query mesh becomes finer. At 192 intervals the worst relative velocity differences among nonzero references were 0.1522, 0.1061, 0.2388 and 0.1410 in table order, all on Sod 3. The worst pressure differences were 0.1238, 0.0890, 0.2772 and 0.1039 on Sod 4. The stationary contact in Sod 6 has zero velocity. Its largest absolute velocity RMS across all resolutions was 1.01 × 10⁻¹⁴, 1.52 × 10⁻¹⁴, 3.24 × 10⁻⁵ and 5.02 × 10⁻¹¹ respectively. Its relative errors are undefined.

## A three-dimensional vortex with variable density

The [refinement script](../../scripts/refinement.py) also checks a smooth velocity with variation along all three axes. Set η = ζ = 0 on the periodic unit cube. Write $y=x-tU$, $U=(0.4,-0.25,0.1)$ and $a=(1,1,1)/\sqrt{3}$. Reduce the first two components of $q=(y_1-y_3,y_2-y_3,0)$ to $[-1/2,1/2)$. With $b=a\times q$, $r=|b|$ and $f=\max(1-9r^2,0)$, use

```math
\rho = 1+0.2\sin(2\pi(y_1+y_2+y_3)),\qquad
v=U+6 f^2 b/\sqrt{\rho},\qquad p=1-0.4 f^5 .
```

The compact vortex has radius 1/3 and vanishes before a change of periodic representative. In the translating frame the velocity is divergence free and tangent to both the level sets of density and the cylinders of constant pressure. The radial pressure derivative is $36 r f^4$, equal to the centripetal force per unit volume. Mass, momentum and energy therefore satisfy the inviscid equations. A test independently checks the differential balances at 100 points and translation by a period in each direction.

For CG, DG and NOEM, advance to T = 0.1 with the default internal step and then repeat with a cap at half the smallest observed step. Use two saved frames, mesh seed 19 and every fourth cell for NOEM. The mesh and the initial nodal values stay fixed within each pair. The comparison uses a different horizon and viscosity from the pretrained operators. It needs no model training.

Normalize by the L² norm of the exact fluctuation from unit density, velocity $U$ or unit pressure. Integrate the compact radial profiles along a cylinder of length $\sqrt{3}$. With $V=\pi\sqrt{3}/9$ the three **squared** norms are $0.02$, $4V/(30\sqrt{0.96})$ and $0.16V/11$. The velocity norm includes all three components. Approximate the field errors by mapping a four-point Gauss rule in each of three coordinates to each tetrahedron. The rule integrates polynomials through degree five. Each table entry reports the larger value across the two meshes. The step difference is the norm of the difference of the two predicted velocity fields with the same normalization.

| Method | Intervals per axis | Initial velocity | Final velocity | Smaller step | Step difference | Final density | Final pressure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CG | 4 | 0.41883 | 0.58390 | 0.58416 | 0.00050114 | 0.93494 | 0.57187 |
| CG | 6 | 0.22512 | 0.41442 | 0.41470 | 0.00057534 | 0.77137 | 0.45356 |
| CG | 8 | 0.13135 | 0.30088 | 0.30107 | 0.00058957 | 0.60863 | 0.33420 |
| CG | 12 | 0.05968 | 0.16603 | 0.16607 | 0.00057062 | 0.34839 | 0.17537 |
| CG | 16 | 0.03377 | 0.09816 | 0.09811 | 0.00052823 | 0.20390 | 0.09674 |
| CG | 24 | 0.01564 | 0.04479 | 0.04477 | 0.00022571 | 0.08352 | 0.03963 |
| DG | 4 | 0.41883 | 0.48413 | 0.48414 | 0.00008276 | 0.94902 | 0.60671 |
| DG | 6 | 0.22512 | 0.31179 | 0.31178 | 0.00004555 | 0.67861 | 0.35137 |
| DG | 8 | 0.13135 | 0.20877 | 0.20877 | 0.00000796 | 0.49164 | 0.24174 |
| NOEM | 4 | 0.41882 | 0.57059 | 0.57084 | 0.00053395 | 0.93113 | 0.56919 |
| NOEM | 6 | 0.22510 | 0.39867 | 0.39897 | 0.00062195 | 0.74733 | 0.44081 |
| NOEM | 8 | 0.13135 | 0.28535 | 0.28543 | 0.00029357 | 0.58093 | 0.32025 |

All 48 trajectories passed the positivity and conservation checks. The largest drift in total mass, momentum or energy was below 1.22 × 10⁻¹³. The largest relative difference between a quadrature estimate of an exact fluctuation norm and its analytic value was below 1.58 × 10⁻⁵. The [data](pdebench-metrics.json) retain the results of each time-step pair. The check used at most six simultaneous local processes with a single numerical thread each.

On this vortex the change between time grids is small compared with the spatial error. Across all three fields and all 24 pairs it stays below 0.00096. At 24 intervals per direction the larger CG velocity error is 0.04479, compared with 0.30088 at eight. The traveling vortex has a prescribed, smooth velocity and a short duration. A similar reduction for a long turbulent trajectory would require separate evidence.

## Training cache consistency

The [training recipe](../../scripts/prepare_models.py) assigns a distinct random stream to each main block and to each supplementary mesh group and block. Before converting the staged files, regenerate every input and force from its original stream and compare the arrays exactly. Recompute the first trajectory of every block with the independently loaded wheel. All 41,536 generated inputs matched and all 755 sampled trajectories matched at every saved node, component and time. This checks one target trajectory per block. It provides no independent reference for the CG discretization.

The verified arrays were copied into a single local cache and read back for exact equality. Each block contains a versioned label recipe, problem signature, resolution, block index, mesh fingerprint and SHA-256 digest covering the metadata and the three arrays. The fit checks them again. Tests change a target, use an alternative topology of the same size, change the recipe, truncate fields and remove the stamp. The preparation command refused each incompatible block. A second fit from the same 384 reaction–diffusion examples on CPU gave the same parameter fingerprint as the first fit. Neither fit used the deployed model directory. With a fresh `OUT`, the second call checks model reuse and the third fits from the verified cache.

```sh
python -B scripts/prepare_models.py --models "$OUT/cold" --cache "$OUT/fresh" --families 1d_reacdiff --iterations 3 --workers 2 --device cpu
python -B scripts/prepare_models.py --models "$OUT/cold" --cache "$OUT/fresh" --families 1d_reacdiff --iterations 3 --workers 2 --device cpu
python -B scripts/prepare_models.py --models "$OUT/warm" --cache "$OUT/fresh" --families 1d_reacdiff --iterations 3 --workers 2 --device cpu
```

Use `PYTHONPATH=src:.` and run the following at the source root to repeat the check on a fully generated cache. Change `root` for a separate cache directory. Exact replay here uses the same executable and library builds. For other builds, inspect the magnitude of any numerical differences before inferring a cause.

```python
from pathlib import Path
import numpy as np
from scientific_solvers import solve
from scientific_solvers.training import _example
from scripts.prepare_models import configurations, chunks, _load_block

root = Path(".local/scientific-solvers/training")
blocks = samples = 0
for key, problem in configurations(True).items():
    for part in chunks(problem):
        path = root / f"{key}-{part.tag}.npz"
        mesh = part.mesh(problem)
        fields, labels, forces = _load_block(path, problem, part, mesh)
        rng = part.generator()
        for i in range(part.size):
            data = _example(problem, mesh, rng)
            x = data.permeability if data.state is None else data.state
            np.testing.assert_array_equal(x, fields[i])
            if data.force is not None:
                np.testing.assert_array_equal(data.force, forces[i])
            if i == 0:
                field = solve(problem, mesh, method="cg", inputs=data, frames=11)
                np.testing.assert_array_equal(field.values, labels[0])
            samples += 1
        blocks += 1
        if blocks % 50 == 0:
            print(blocks, samples, flush=True)
assert (blocks, samples) == (755, 41536)
print(blocks, samples)
```

## Software and workbench checks

Run in the existing local Python 3.14.8 environment. The [command registry](../COMMANDS.md#development-checks) lists the exact source, OS and browser checks. The toolbox suite passed all 302 tests in the checkout. A separate 15-test suite exercises the historical study tooling. Ruff formatting, Ruff lint, strict mypy on 70 source files, relative-link checks and `git diff --check` passed. Seven Python examples across the README, input and NOEM guides ran from an empty output directory. Both specialized NOEM examples ran, including the HTML and VTK plate exports. The generated plots and models remain local.

### Distribution

Use a fresh output directory and the existing Hatchling 1.32.4 builder. In this checkout the builder was `.local/t008-reconstruction-01/env/bin/python`. It ran separately from the numerical test environment. No software was installed in either environment.

```sh
BUILDER=.local/t008-reconstruction-01/env/bin/python
"$BUILDER" -IB -m hatchling build -t wheel -d "$OUT"
"$BUILDER" -IB -m hatchling build -t sdist -d "$OUT"
python -B -m zipfile -e "$OUT"/scientific_solvers-*.whl "$OUT/wheel"
mkdir -p "$OUT/sdist"
python -B -m tarfile -e "$OUT"/scientific_solvers-*.tar.gz "$OUT/sdist" --filter data
export PYTHONPATH="$(realpath "$OUT/wheel")"
cd "$OUT"/sdist/scientific_solvers-*
python -B -c 'import scientific_solvers as s; print(s.__file__, s.__version__)'
python -B -m pytest -q -o pythonpath=.
python -B -m scientific_solvers list
```

The wheel SHA-256 is `5f92d3d98f882d937b969613ab8e2f9b62a323a4e63a3774ea8ad13e1a49fdc3`. All 52 entries are package files or distribution metadata. Compare each module, typing marker and web resource to the original bytes and check the console script entry point. The wheel and source distribution exclude study data, models, HDF5 samples and the owner's documents. The local operator archive has its own manifest. Each of its 85 file digests, model fingerprints and 375 preset mappings was verified after extraction. Prediction from the extracted wheel worked without importing PyTorch.

The wheel used the extracted model set to repeat the generated matrices and the two matrices using stored HDF5 byte ranges. Compare records by filename, mesh, method and input mode. The same 57 final training snapshots and 52 repeated transient snapshots give 436 prediction comparisons on both evaluation grids. The second pass requires no network access. The comparisons use identical observations on each pass. All 3,680 generated records and 936 records with archived inputs matched the original results, as did the 436 comparisons.

### Browser and first use

The [Chromium exercise](../../scripts/browser.py) ran with HeadlessChrome 156.0.8078.4 and a local test service at port 8893. It inspected all 375 preset mappings through the document controls and checked 11 page states at 10 viewport sizes from 320 to 1,440 pixels wide. All 110 layout checks passed on the source and wheel builds. The [interaction script](../../scripts/browser.js) covers mesh import and export, cell painting, a three-case unstructured NOEM sweep, independent CG comparison, downloads, DG traces, a 3D section, playback, saved JSON, invalid input, file search, neural prediction, cancellation and history. The data exercise covers explicit projection, pre-run transfer checks, file observations and reopening a saved field. An independent HTTP check previewed all 375 neural presets with the verified local models. No sample path was configured on the normal service.

To repeat the browser check without external files, create a synthetic advection fixture in an empty private directory, start the wheel's workbench with the extracted model directory, then run the browser command from a second shell at the source root. The last saved sample time of 1.995 tests time interpolation. The extra coordinate checks that the reader selects the last stored field. The synthetic input has no part in the published data comparisons.

```sh
mkdir -p "$OUT/fixture"
python -B - "$OUT/fixture" <<'PY'
from pathlib import Path
import sys
import h5py
import numpy as np
x = (np.arange(256) + 0.5) / 256
t = np.linspace(0, 1.995, 201)
with h5py.File(Path(sys.argv[1]) / "1D_Advection_Sols_beta0.1.hdf5", "x") as f:
    f["x-coordinate"] = x
    f["t-coordinate"] = np.append(t, 2.01)
    f["tensor"] = np.sin(2 * np.pi * (x[None, None, :] - 0.1 * t[None, :, None]))
PY
PYTHONPATH="$OUT/wheel" python -B -m scientific_solvers serve --port 8893 --models "$OUT/models" --data-dir "$OUT/fixture"
```

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --port 8893 --output "$OUT/browser" --observe-training
```

A separate empty model store tested first use for every default family. For each family, a neural job without a model was rejected. The workbench then generated 48 independent CG examples and fitted the small CPU model. Verify the transition from missing to ready, monotone job progress, field shape, final time, persisted fingerprint and unverified validation status. All 22 predictions, one per mesh type and family, were downloaded as NPZ, reloaded and matched the corresponding Python prediction exactly. These small fits are separate from the 85 offline models. The [metrics](pdebench-metrics.json) include their identities and sample counts in `workbench_cpu_training`.

## Reproduction

The command lines below reproduce the numerical jobs with fresh output files in a private working directory. The [command registry](../COMMANDS.md) covers installation assumptions, the refinement commands for individual HDF5 files and the browser setup. Use the existing scientific-solvers Python 3.14 environment. The local runs used an Intel Core i7-11800H CPU, an NVIDIA RTX 3060 laptop GPU, NumPy 2.5.4, SciPy 1.18.1, h5py 3.16, meshio 5.3.5 and PyTorch 2.14.1 with CUDA 13.2. The current directory must be the checkout root. Use a fresh `$OUT` outside version control.

```sh
export PYTHONPATH=src
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B scripts/prepare_models.py --all-presets --workers 7 --device cuda --models "$OUT/models" --cache "$OUT/cache"
python -B scripts/verify_presets.py --workers 4 --models "$OUT/models" > "$OUT/generated.jsonl"
python -B scripts/verify_presets.py --workers 4 --models "$OUT/models" --defaults > "$OUT/defaults.jsonl"
python -B scripts/verify_operators.py --models "$OUT/models" > "$OUT/operators.json"
python -B scripts/verify_operators.py --all-presets --workers 3 --models "$OUT/models" > "$OUT/operators-all.json"
python -B scripts/refinement.py > "$OUT/refinement.json"
python -B scripts/refinement.py --gas > "$OUT/gas.json"
python -B scripts/refinement.py --vortex > "$OUT/vortex.json"
python -B scripts/check_dynamics.py > "$OUT/dynamics.jsonl"
python -B scripts/check_dynamics.py --dam > "$OUT/dam.jsonl"
python -B scripts/check_dynamics.py --stability > "$OUT/stability.jsonl"
python -B scripts/check_shocks.py --models "$OUT/models" > "$OUT/sod.jsonl"
python -B scripts/compare_assembly.py > "$OUT/assembly.jsonl"
```

Preparation can reuse validated local models and cached input blocks. The actual checks used staged directories, with 47 unchanged models, 36 regenerated gas models and two regenerated water and incompressible models. The latter used `python -B scripts/prepare_models.py --workers 3 --families swe ns_incom --device cuda` with a separate model directory. Four additional local workers supplied pending input blocks after their gas blocks had finished. At most seven workers generated labels, and at most two models were fitted concurrently on the single GPU. The execution matrices were split with `--method cg dg noem` and `--method neural`, and joined by filename, mesh and method. The split preserves each case's ordinal seed. Hardware and library differences can change fitted weights. The recorded fingerprints identify the local artifacts.

For the unresolved cosine in the [transfer check](#projected-transient-inputs), its dependence on the first coordinate alone permits a one-dimensional interpolation control.

```python
from math import pi
import numpy as np
from scientific_solvers import make_mesh, MESHES
from scientific_solvers.sampling import project_to_nodes

axis = (np.arange(64) + 0.5) / 64
wave = np.cos(16 * pi * axis)
for d in (1, 2, 3):
    axes = (axis,) * d
    box = ((0.0, 1.0),) * d
    q = np.broadcast_to(wave.reshape((64,) + (1,) * (d - 1)), (64,) * d)
    data = np.column_stack((q.ravel(), np.ones(q.size)))
    for kind in MESHES:
        m = make_mesh(box, 8, kind=kind, seed=12)
        z = project_to_nodes(m, axes, data, tuple(range(d)))
        u = np.interp(m.points[:, 0], axis, wave, period=1.0)
        assert np.array_equal(z[:, 1], np.ones(len(z)))
        print(
            d,
            kind,
            np.sqrt(np.mean(u**2)),
            np.sqrt(np.mean(z[:, 0] ** 2)),
            m.volumes @ z[m.cells, 0].mean(axis=1),
        )
```

For offline checks on authorized local copies, set `DATA` to a flat directory or the root of the official folder tree. Set `OUT` to the same directory as above. The following commands select the same filenames and forward observations. The recorded run used the same reader and evaluation functions over cached HDF5 byte ranges.

```sh
python -B scripts/check_observations.py --data-dir "$DATA" > "$OUT/conditions.json"
python -B - "$DATA" "$OUT" <<'PY'
from pathlib import Path
import subprocess
import sys
from scientific_solvers import PRESETS

data, out = map(Path, sys.argv[1:])
models = out / "models"
train = [name for name, p in PRESETS.items() if p.split == "train"]
files = train + ["1D_diff-sorp_NA_NA.h5", "2D_diff-react_NA_NA.h5",
                 "2D_rdb_NA_NA.h5", "ns_incom_inhom_2d_512-0.h5"]
with (out / "samples.jsonl").open("x") as stream:
    subprocess.run([sys.executable, "-B", "scripts/verify_presets.py",
                    "--workers", "2", "--data-dir", data, "--models", models,
                    "--files", *files], stdout=stream, check=True)
for name in train:
    path = data / name
    if not path.is_file():
        path = data / PRESETS[name].relative_path
    for projected in (False, True):
        if projected and PRESETS[name].family == "darcy":
            continue
        suffix = ".projected.json" if projected else ".json"
        flag = ["--project-input"] if projected else []
        with (out / (name + suffix)).open("x") as stream:
            subprocess.run([sys.executable, "-B", "examples/observations.py",
                            path, "--models", models, *flag], stdout=stream, check=True)
transient = [name for name in files if PRESETS[name].family != "darcy"]
with (out / "projected.jsonl").open("x") as stream:
    subprocess.run([sys.executable, "-B", "scripts/verify_presets.py", "--workers", "3",
                    "--data-dir", data, "--models", models, "--project-input",
                    "--files", *transient], stdout=stream, check=True)
PY
```

## Internal engineering review

Subject: 8cd49d8c6f75c1ee827e092d81d261fd73df09681afedd927e350205e47f5b0f

Codex performed the implementation and separate self-review on 16 December 2026 in Asia/Shanghai under the owner's delegation. The subject is the SHA-256 of a sorted, LF-terminated list of 93 file digests and relative names in `sha256sum` format. It includes the source, tests, examples, verification scripts, study tooling, CI workflow, build and ignore files, README, commands, catalogue, architecture guides, ADR-0005, measurements and screenshot. The report and handoff themselves are outside the digest. The full checkout holds the local inventory at `.local/pdebench-01/subject.sha256`.

- **P1.** There is one distribution and one public method list. The legacy product entry points, finite-difference and finite-volume paths, routing experiments and duplicate interfaces are absent from the source and build. The historical ledger verifies its original software against the archived Git revision.
- **P2.** The pinned filenames and paths agree with the inventory digests. Tests cover grouped, time-major, component, coefficient and forcing data. All 11 families were exercised with selected non-test HDF5 inputs. Other samples and file availability remain unverified.
- **P3.** Structured and unstructured cases, imported boxes, periodic traces, boundary loads and mesh rejection paths passed their tests. The refinement, contact, shock, balance and vortex results support the stated numerical scope. Accuracy remains sensitive to spatial resolution and physical regime.
- **P4.** Frozen inference uses no targets. The 85 physics keys have distinct verified artifacts. Matched controls check all keys and both mesh types. The learned element assembly is experimental. Weak pressure and velocity predictions and large errors on strong shocks limit predictive claims.
- **P5.** The English workbench exposed all 375 presets. Jobs, region editing, stopping, result recovery, mesh exchange, batch downloads and observations passed the browser checks. The loopback server and interactive limits are intended for a single user.
- **P6.** The four matrices and offline field comparisons replayed from the wheel. The table check verified 608 displayed numerical values against the recorded data. Product checks confer no credit on the historical study. No public release, official test score or client acceptance is implied.

Verdict: accept
