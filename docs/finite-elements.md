# Basics, finite element methods and solution views

Use [Schemes](http://127.0.0.1:8765/#schemes) to explore a problem, [the CLI](COMMANDS.md#finite-element-library) to repeat a study, or `scientific_solvers.fem` to assemble your own weak form. The library uses CPU NumPy and SciPy. It needs no external model, FEM installation or data download.

## First study

For a ready-made study use **Open** and select a JSON file from the examples directory. Continue to **Run** to start a comparison or convergence study. Each file contains a setup only. You can edit any setting before running.

| Setup | What to look for |
| --- | --- |
| [Advection convergence](../examples/advection-convergence.json) | Compare four CG and DG orders over four mesh levels, then use the same solvers on PDEBench advection. |
| [Raise degree](../examples/advection-degrees.json) | Keep six irregular intervals fixed and compare the errors and sizes of CG and DG spaces at five polynomial degrees. |
| [Viscous Burgers](../examples/burgers-convergence.json) | Check a nonlinear conservation law against a translating, decaying Cole–Hopf solution. |
| [Poisson comparison](../examples/poisson-comparison.json) | Compare four methods on the unit square. Inspect the error against the sine solution, switch the baseline and zoom into a pressure trace. |
| [Adaptive Poisson](../examples/poisson-adaptive.json) | Compare H¹, SIPG and DPG on one mesh refined twice around a Gaussian. Inspect a DPG residual and the shared mesh. |
| [Wave comparison](../examples/wave-comparison.json) | Play 41 frames of an unforced second mode. Pin a point on the unstructured line and zoom into either curve. |

To set up the Poisson comparison by hand, follow these steps.

1. Start the server with `PYTHONPATH=src python -B -m scientific_solvers serve`. In **Equation**, open **Basics** and select **2D** in the **Poisson** row.
2. In **Physics**, keep the sine source, unit conductivity and zero boundary value. The solution on the unit square is `sin(πx) sin(πy) / (2π²)`.
3. In **Method**, choose **Compare methods**. Compare **Continuous FEM**, **Discontinuous FEM**, **Mixed RT–L²** and **Isogeometric**.
4. Choose **Structured** in **Solver setup**. Set the continuous method to degree 3 and partial assembly. Use degree 2 for the mixed flux, penalty 6 for symmetric IP and conjugate gradients for the isogeometric system. Each row owns its degree, solver and applicable penalty or enrichment.
5. Review the settings and run. The job starts up to four methods together. **Stop** cancels the group and keeps completed results. Each sweep value gets its own group.
6. In **Results**, switch between **Fields**, **Differences** and **Error**, pick a **Baseline**, pin a probe and inspect a method. The **Method summary** separates the L² error against the analytic solution from the distance to the chosen baseline. **Inspect** includes the solver's algebraic residual and the original DOF counts.

To see local refinement, choose **Gaussian** as the source, remove the isogeometric and tensor methods and turn on **Adaptive mesh refinement**. The **Marking fraction** allocates a share of the squared residual to the marked cells. Try two levels at 0.5. The preview, computation and exported mesh use the refined grid. All methods and all parameter cases share the mesh selected from the first case.

## Equation libraries

Use **Schemes → Basics** for analytic verification or **Schemes → Applications** for variable inputs in the eleven application families. A single application scheme can [generate training data](workspaces.md#turn-a-scheme-into-data) or serve as a classical component in Orchestrators. Use **Benchmarks** to select published cases, combine methods with learned models or compare them with a shared reference.

The [equation selector](reports/basics-equations.png) groups dimensions in one row. The Basics IDs use the model name followed by `_1d`, `_2d` or `_3d`. All 19 default scenarios have an analytic solution. User edits can remove it. The Physics step identifies valid profiles and coefficient requirements.

| Basics model | Dimensions | Exact verification data | Related application |
| --- | --- | --- | --- |
| `advection` | 1, 2, 3 | Periodic sine, waves, Gaussian or constant with prescribed velocity and phase in radians. Evaluate the initial field at x − vt. | 1D PDEBench advection uses sampled data, speed β and a phase in turns. |
| `burgers` | 1 | Periodic Cole–Hopf solution. Set viscosity ν > 0, mean velocity, phase and contrast of magnitude below one. | PDEBench Burgers uses diffusivity ν/π. |
| `poisson` | 1, 2, 3 | Sine source, or constant source on an interval, with a constant boundary value | 2D Darcy uses a permeability field that can jump inside a tensor element. |
| `heat`, `wave` | 1, 2, 3 | First or second sine mode with zero forcing. The wave starts at rest. | Verify temporal accuracy separately from spatial refinement. |
| `elasticity` | 2, 3 | Manufactured clamped displacement field and matching vector load | Check vector assembly and symmetric gradients. |
| `maxwell`, `grad_div` | 2, 3 | Eigenmodes with zero tangential or normal trace, respectively | Check oriented edge and flux elements. |

For a successful FEM-only run on a generated mesh, **Apply to PDEBench** and **Check in Basics** appear for the three paired applications above. The new setup carries the methods, degrees, assembly options, base mesh settings, frame count and optional step cap. From a degree study the workbench uses the degree in view. The CLI and Python use the largest degree in the sequence. The target supplies fresh physical parameters, initial data and boundary conditions. Selecting a preset changes the physics and preserves the solver settings. The source remains available through its library tab and **Runs**. Sweeps, refinement plans, file samples, trained models and user meshes never transfer implicitly.

```python
from pathlib import Path
from scientific_solvers.studies import decode, paired_study, run_study

setup = decode(Path("examples/advection-convergence.json").read_bytes())
applied = paired_study(setup, preset="1D_Advection_Sols_beta0.1.hdf5")
summary = run_study(applied, Path("advection-application.zip"))
print(summary["status"], summary["validation"])
```

### Measure convergence

Choose **Compare methods** to see a list of selected runs and a degree selector for each. **+ Add order** copies the selected formulation to another degree. Keep at most four runs. In **Solver setup**, enable **Convergence study**. Select **Refine mesh** and choose two to four levels. The interval counts double along each axis. A generated unstructured mesh uses the same seed at every level. The meshes need not be nested.

The final spatial error is `E = (∫ |u_h − u|² dx)^(1/2)`, evaluated by overintegrated quadrature on the native solution. With `h` equal to the largest simplex diameter, the observed order is `log(E₀ / E₁) / log(h₀ / h₁)`. For box methods, `h` is measured on the shared sampling mesh. Zero or unresolved errors and nondecreasing diameters give a dash. Negative slopes can be meaningful, including when time error or roundoff dominates. A degree-p polynomial space alone provides no convergence guarantee.

Select a level heading or the mesh menu to inspect a completed case. Use the component selector for vector fields, **Save SVG** for the logarithmic plot and **Download ZIP** for `convergence.csv` and the solutions. The table measures the last frame. Field errors and probes follow the active frame. Parameter sweeps and adaptive Poisson studies have separate controls.

![Final L² errors and observed rates for four methods and polynomial degrees](reports/basics-convergence.png)

### Raise degree on a fixed mesh

Choose each formulation once, select **Raise degree** and pick between two and eight increasing degrees supported by all selected methods. An imported mesh also supports this mode. With an analytic reference, the chart plots error on a logarithmic vertical axis against polynomial degree. Select a degree heading to compare fields at that degree. The table gives the number of degrees of freedom for each run. A fixed diameter gives no mesh slope, so the order column in `convergence.csv` stays empty.

In a setup file use `"convergence": {"degrees": [1, 2, 4, 6, 8]}` with `"methods": ["cg", "dg"]`. Omit `fem.*.degree` or give the first degree for every method. Each degree is checked against the case budget before any simulation runs. For mesh slopes instead, give `"convergence": 4`. Both modes require a reference and fixed physics.

![Fixed-mesh convergence on six unstructured line elements](reports/basics-degrees.png)

## Zoom and inspect

| Goal | Controls |
| --- | --- |
| Zoom to a point | Place the cursor over the plot and turn the wheel, or pinch with two fingers. The toolbar also has **+** and **−**. Zoom spans 100% to 6400%. |
| Select an area | Use the dashed rectangle button or hold **Shift** and drag. Press **Escape** to cancel. The selected rectangle fits the existing plot proportions. |
| Move the window | Drag a zoomed plot, or focus it and use the arrow keys. Use **+**, **−** and **0** from the keyboard. |
| Restore the domain | Double-click the plot, select **Reset** or press **0** or **Home**. |
| Read curves | **Fit Y** uses the visible x interval when zoomed. Turn it off to position both axes manually. |
| Read maps and slices | Toggle solver edges, choose the section normal and slide the cutting plane. A single field also has a surface view with a separate camera. |
| Compare values | Hover for the physical position. Click to pin. All comparison panels share the window and probe. Return from **Inspect** with **Comparison**. |
| Export | Save the visible figure. CSV metrics use the full domain. NPZ, field CSV, JSON and VTU exports do not crop the solution. |

![Signed errors on a common scale for three polynomial fields](reports/basics-errors.png)

Changing the zoom keeps the simulation and its observations intact. The browser redraws the axes and visible shapes. It evaluates polynomials inside the original cells as the view grows. Colors use sampled ranges, including interior data. A raster image or extrema of the display samples can miss a polynomial extremum. For numerical work, use the field or a quadrature observation. A probe on a jump reads the side hit by the pointer. To choose a side explicitly, pass a cell to `Solution.at` in Python.

## Method selection

Use `methods_for(family)` for method groups, `method_groups(family)` for their variants and `formulations_for(family)` for the exact IDs accepted by `solve`. Run `python -B -m scientific_solvers list --methods advection_2d` to see default settings. A group has a default formulation. Degree 1 uses the same control and entry point as higher degrees. For the 22 formulation IDs below, **scalar elliptic** covers Poisson and PDEBench Darcy.

| ID | Formulation | Applicable studies |
| --- | --- | --- |
| `cg` | Conforming degree-p continuous Galerkin | Scalar elliptic, elasticity, heat, wave, advection, Burgers and all PDEBench families |
| `dg` | Discontinuous Galerkin with symmetric interior penalty for diffusion, upwind flux for linear transport or a model-specific numerical flux | Same as `cg`. Linear advection also supports p = 0. |
| `condensed` | Eliminate cell-interior DOFs and reconstruct after the trace solve | Scalar elliptic, elasticity, Maxwell, grad-div |
| `cr` | Nonconforming Crouzeix–Raviart with shared facet means, p = 1 | Scalar elliptic in 2D or 3D |
| `iipg`, `nipg` | Incomplete and nonsymmetric interior penalty DG | Scalar elliptic, elasticity |
| `mixed` | Raviart–Thomas flux and discontinuous degree-(p−1) pressure | Scalar elliptic in 2D or 3D |
| `hybrid` | Hybridized mixed solve on pressure traces, with local flux and pressure reconstruction | Scalar elliptic in 2D or 3D |
| `hdg` | Primal hybridizable DG with a degree-p facet unknown | Scalar elliptic |
| `dpg` | Primal discontinuous Petrov–Galerkin with enriched tests, normal flux trace and local residuals | Scalar elliptic |
| `iga` | Isogeometric analysis on a clamped, single tensor-product patch | Scalar elliptic on a structured mesh |
| `nd` | First-kind Nédélec edge elements in H(curl) | Definite Maxwell |
| `rt` | Raviart–Thomas elements in H(div) | Grad-div |
| `q_h1`, `q_dg` | Tensor CG or DG on quadrilaterals and hexahedra. Use symmetric IP for diffusion and upwinding for advection. | Scalar elliptic, elasticity, heat, wave, advection in 2D or 3D |
| `q_mixed` | Tensor Raviart–Thomas with discontinuous tensor pressure | Scalar elliptic in 2D or 3D |
| `q_nd`, `q_rt` | Tensor edge and flux elements | Definite Maxwell and grad-div respectively |
| `supg`, `q_supg` | Streamline-upwind Petrov–Galerkin, including the time derivative in the tested residual | Advection. The tensor choice uses a structured 2D or 3D mesh. |
| `central`, `q_central` | Conservative DG with central flux, p ≥ 0 | Same as `supg` for mesh compatibility |

The default `cg` and `dg` degrees are 2 for Basics and 1 for PDEBench. `neural` and `noem` keep their own model and region controls. On PDEBench, advection and smooth Burgers elevate the same piecewise-linear input for every order. The other nonlinear applications evolve positive-mass Bernstein coordinates and convert to physical nodal fields for output. Darcy integrates the supplied permeability on the original sampling simplices, including material jumps inside a Cartesian box. See [PDEBench](pdebench.md) for input conventions and limitations.

### Time integration and degree

| Model | Default | Other choices and accuracy considerations |
| --- | --- | --- |
| Linear advection | `integrator="taylor"` | For the linear system use the smallest positive multiple of four above p. The stable step may shrink with p. `midpoint` is second order and implicit. The continuous Galerkin form can lose an order for even p. Test SUPG or upwind DG alongside it. |
| Heat and wave | `crank_nicolson` and `newmark`, respectively | These use second-order time stepping. Choose `radau` for a higher-order implicit scheme when testing spatial convergence. The Python heat builder also supports θ between 0.5 and 1. |
| Smooth periodic Burgers | `scheme="galerkin"` on Basics | Consistent mass, overintegrated nonlinear flux, Rusanov interface flux for DG and implicit viscosity. The time integrator uses Radau IIA. Use a smaller step if the nonlinear stages fail to converge. |
| PDEBench Burgers | `scheme="graph"` | Supports outflow and periodic boundaries. For a smooth periodic input one can select `galerkin`. Graph dissipation, sensors and positivity controls can limit observed order. |
| Remaining nonlinear benchmarks | Model-specific time steppers | Check temporal refinement, conservation, admissibility and input resolution separately. Increasing p refines the trial space while the limiter and time scheme remain active. |

Radau IIA uses the smallest number of stages s with `2s − 1 ≥ p + 1`. A prescribed time step is an upper bound. The solver lands on every requested frame. Numerical error also depends on the mesh, boundary treatment, smoothness and material jumps. See the [measured orders](reports/basics.md).

### Study settings

A study accepts one `method` or two to four entries in `methods`. The `fem` object holds controls keyed by each selected FEM entry. Specify repeated orders as `"methods": ["dg@0", "dg@2", "cg@2"]` in a linear advection study. Each tag sets the polynomial degree. A conflicting explicit degree is rejected. In Python call `solve(..., method="dg", degree=2)` directly. A tag is only a way to distinguish entries in a study.

Submit a setup to `POST /api/preview` or `POST /api/jobs` with the headers in the [command registry](COMMANDS.md#multi-method-workbench). The browser opens the complete setup produced by **Save setup** or `POST /api/setup`. The following example compares four formulations on one adaptive Poisson mesh.

```json
{
  "problem": {"family": "poisson_2d", "profile": "sine"},
  "methods": ["cg", "mixed", "hdg", "dpg"],
  "mesh": {"kind": "structured", "resolution": [6, 6]},
  "adapt": {"levels": 1, "fraction": 0.5},
  "fem": {
    "cg": {"degree": 3, "assembly": "partial", "solver": "cg"},
    "mixed": {"degree": 2, "solver": "direct"},
    "hdg": {"degree": 2, "penalty": 4.0},
    "dpg": {"degree": 1, "enrichment": 2}
  }
}
```

- **Mesh.** The domain is a product of one to three intervals. The ordinary mesh stores straight simplices. Structured meshes also support native Cartesian boxes and unit-weight identity spline patches. The `q_` and `iga` choices require a structured grid. An adaptive pilot produces an unstructured simplex grid. It supports one to three refinement levels for Poisson.
- Most simplex CG and DG studies allow up to degree 32 on lines, 10 on triangles and 7 on tetrahedra, subject to the case budget. Nonlinear line studies stop at 16. In 3D elasticity the caps are 5 for CG and 4 for DG. Tensor methods stop at 4 in 2D and 3 in 3D. Other specialized forms expose their own limits in the catalogue. CR has a fixed degree of 1.
- Static condensation starts at p = d+1 for H¹, d for Nédélec and 2 for Raviart–Thomas. DPG enrichment starts at max(1, d−1) and goes to 3 in a study.
- **Assembly.** Conforming uncondensed elliptic methods support full or partial assembly. Full assembly defaults to a direct solve. Partial assembly defaults to Jacobi-preconditioned conjugate gradients. All methods check the free-row residual. A small algebraic residual says nothing about discretization error.
- **Solver.** Direct, CG, GMRES, MINRES and BiCGSTAB are available as appropriate. The mixed saddle system excludes CG. IIPG and NIPG also exclude MINRES. A positive penalty multiplier alone cannot guarantee coercivity on every mesh.
- The study validator checks local block storage, global unknowns, histories and polynomial samples before launching high-order work. Reduce resolution, order, refinement levels or saved frames if prompted.
- The Python library constructs bases by degree. On simplex H¹ and L² lines, degree 7 and above use Gauss–Lobatto sites by default. Barycentric evaluation supports higher orders than the default equispaced binary64 limit of 32. Quadrature rules allow at most 2,048 sites per axis. Local assembly, memory, stability, time stepping and finite precision constrain the useful order much earlier. These limits apply independently of any theoretical approximation order.

## Python building blocks

The Python package uses real CPU binary64 arrays. Construct fields from compatible numeric arrays. Field coefficients, DOF maps, quadrature arrays and saved solutions are detached and read-only. No solver changes global dtype, device or threading policy. Use explicit export from a device or differentiable framework before supplying data. Array conversion here has no gradient semantics.

```python
from scientific_solvers import fem, make_mesh

m = make_mesh([(0.0, 1.0), (0.0, 1.0)], 8, kind="unstructured")
v = fem.Space(m, "H1", degree=2)
a = fem.diffusion(v).assemble()
b = fem.load(v, 1.0).assemble()
r = fem.solve_linear(a, b, essential=fem.essential(v, 0.0))
u = fem.Field(v, r.x)
print(u.integral(), u.at([0.3, 0.6]), r.residual)
```

`fem.poisson(m, 1.0, degree=2)` composes these steps. The lower-level functions use `method="cg"` for continuous Galerkin. The general study API uses `method="cg"` with the requested `degree`. Use `method="dg"` for symmetric IP in a scalar elliptic study, or `method="sipg"` in the lower-level `fem.poisson` builder. A linear `solver="cg"` always means conjugate gradients.

### Spaces and DOFs

| Mathematical space | Python construction | Coefficient meaning |
| --- | --- | --- |
| H¹ | `Space(m, "H1", p)` | Shared degree-p nodal values |
| L² | `Space(m, "L2", p)` | Local degree-p nodal values, including p = 0 |
| H(curl) | `Space(m, "ND", p)` | First-kind Nédélec basis with oriented tangential traces |
| H(div) | `Space(m, "RT", p)` | Raviart–Thomas basis with oriented normal traces |
| Numerical traces | `TraceSpace(m, p, continuous=True)` or `TraceSpace(m, p)` | Shared H¹ᐟ² nodes or independent facet polynomials for broken scalar and oriented H⁻¹ᐟ² traces |
| Rational splines | `NURBSPatch(knots, degrees, control, weights)` | Rational basis on a single clamped patch with positive weights |
| Nonconforming scalars | `Space(m, "CR", 1)` | Shared facet means on triangles or tetrahedra |

Replace `Space` with `TensorSpace` for H¹, L², ND and RT on Cartesian boxes. H¹ and L² take a `components` argument, with components interleaved at each node. A simplex ND or RT basis uses the trimmed polynomial convention. Order 1 is the lowest order, often called ND0 or RT0. Use `project` for a physical vector and `Field.evaluate` for its values. Individual coefficients of these bases are not Cartesian vector samples. The mapping `TensorSpace.cell_boxes` associates sampling simplices with the tensor elements.

Basis tables have axes `[cell, quadrature point, local dof, output]`. `Space.tabulate` accepts barycentric coordinates, `TensorSpace.tabulate` accepts unit-box coordinates, and `NURBSPatch.tabulate` accepts parametric coordinates. `Field.evaluate` returns `[cell, point, output]`. Gradients flatten the pair (component, spatial axis). Face data follow the mesh's aligned vertex order. Trace signs convert one fixed normal into each adjacent cell's outward normal.

### Forms, boundary conditions and linear algebra

- `bilinear(trial, test, trial_op=..., test_op=..., coefficient=...)` integrates a trial value or derivative against a test value or derivative. The matrix rows belong to the test space. Choose `value`, `grad`, `div`, `curl` or `symgrad` with compatible input and output dimensions. `load` integrates a source against the chosen test expression.
- `mass`, `diffusion`, `convection`, `curl_curl`, `div_div` and `elasticity` are common volume forms. `boundary_load`, `boundary_mass`, `boundary_form` and `trace_jump` provide surface and skeleton terms. `cross_matrix` constructs the cross-product map. `dg_diffusion`, `dg_elasticity` and `dg_advection` assemble discontinuous fluxes.
- A coefficient can be a constant, an array with the appropriate physical shape, `CellData` or a vectorized function of physical coordinates with shape `[cell, point, axis]`. The function returns one scalar, vector or matrix per site. Supply `CellData(values, on_simplices=True)` for a different coefficient on each simplex inside tensor boxes.
- Boundary tags are signed one-based coordinate indices. Use `(-1,)` for the lower x side and `(1, -2)` for the upper x and lower y sides. Omit tags for the full exterior. `essential` applies nodal data, a tangential vector for ND or scalar outward flux for RT. `trace_projection` computes an L² projection on the selected boundary.
- `ElementMatrix.apply` acts with stored element blocks. `assemble` produces CSR. `PartialForm` stores quadrature data and applies the operator without building the local or global matrices. It accepts the same operators and coefficient as `bilinear`. Use `.as_operator()` with a Krylov solver. `solve_linear` accepts a preconditioner acting on the free rows.
- `eliminate` takes a local Schur complement. `static_condensation` solves the reduced system and recovers the interior. `eigenmodes` solves a symmetric generalized eigenproblem with mass normalization. `interpolate`, `project`, `transfer`, `discrete_operator` and `prolong` construct fields and maps. `mark` and `refine` support a residual-driven loop.

See [the runnable examples](../examples/finite_elements.py) for mixed boundary conditions, conservation, adaptive refinement, a quarter-annulus patch and a matched four-way calculation.

### Method coverage and limits

The reference lists are the [MFEM features](https://mfem.org/features/) and [MFEM example selector](https://mfem.org/examples/). The [weak form examples](https://mfem.org/fem/) and [bilinear integrator catalogue](https://mfem.org/bilininteg/) also inform this API.

| Reference technique | Implemented use |
| --- | --- |
| Galerkin | Scalar and vector elliptic forms, heat, wave and transport |
| Mixed finite elements | Indefinite RT–L² Darcy system with flux `q = −k ∇u` |
| Discontinuous Galerkin | Three interior penalty variants with weak boundary data, transport with central or upwind flux |
| Isogeometric analysis | Rational geometry, knot insertion, physical derivatives and scalar Poisson |
| Discontinuous Petrov–Galerkin | H¹ trial field, independent normal trace of `k ∇u`, local Riesz inverse in the enriched broken H¹ norm |
| Hybridization | Eliminate flux and pressure around a pressure trace, or eliminate the broken scalar in primal HDG |
| Static condensation | Eliminate local interior unknowns from scalar, elasticity, curl-curl and grad-div systems |
| Adaptive mesh refinement | Residual and flux jumps or DPG test residuals, Dörfler marking, conforming edge bisection and transfer |
| Partial assembly | Weighted quadrature operators, transpose, diagonal and scalar tensor sum factorization |

For a simplex residual estimate, the volume term is the diameter squared times the squared L² norm of `f + k Δu`. Share each interior normal-flux jump contribution equally between the neighbors, scaled by the smaller cell diameter. This estimator assumes cellwise constant scalar k and full Dirichlet conditions. `adaptive_poisson` yields each solve and its indicators. Specify `method="dpg"` to use the broken test residual instead. `cycles` includes the initial solve. In a study, `adapt.levels` counts refinements after it.

The study mesh covers an interval, rectangle or rectangular solid. Independent Python spline patches can have curved geometry. General multipatch coupling, prism and pyramid elements, arbitrary curved unstructured grids, distributed computation, GPU kernels and external solver suites are outside this implementation. The library has no MFEM binary or file-format dependency. See the [formulation checks](reports/fem-zoom.md) and [current verification record](reports/basics.md) for measured coverage.

## Native results and error interpretation

`Solution.save` writes a data-only NPZ. `Solution.load` restores it. Vertex-only fields use `scientific-solvers/field/1`. Native coefficients use `scientific-solvers/field/2` or, for lines using Gauss–Lobatto sites, `scientific-solvers/field/3` with the interpolation nodes. Earlier `h1`, `sipg` and `upwind` archives can still be read. New choices use `cg` and `dg`. Retrieve the actual approximation with `u = solution.finite_element(frame=-1)`. For steady methods, `solution.native.flux`, `.trace` and `.indicators` carry auxiliary data where defined.

- `solution.values`, `field(name)` and `local(name)` expose coarse vertex samples. Broken fields keep cell-local values, including both traces. `solution.at`, `on_grid`, `integral` and `u.l2_error` use the native field. A tensor `Solution.at(cell=...)` expects the sampling simplex ID. The lower-level `Field.at(cell=...)` expects a native element ID.
- Use `python -B -m scientific_solvers solve advection_2d --method dg --degree 4 --view field.json` to create a standalone view, or call `scientific_solvers.workbench.save_view(solution, "field.json")`. Use **Open** to inspect it. Analytic reference coefficients are included when the profile has a known solution.
- The workbench JSON includes mesh topology, display samples and local polynomial data when needed to evaluate offline probes. CSV and VTU describe display samples. The ZIP collects the setup, summary and each completed NPZ. Use NPZ to recover the original coefficients and connectivity.
- `comparison.compare_analytic(solution, frame=-1)` reports spatial L² errors by quadrature for translated advection profiles, the smooth Burgers wave, the sine Poisson problem, the one-dimensional constant-source Poisson problem, unforced heat and wave sine modes, manufactured elasticity and Maxwell or grad-div eigenmodes. It returns `None` for other inputs. A zero reference has no relative error. The single-run summary reports final errors. The comparison chart also follows the active frame. For Basics with a known solution the downloaded JSON includes numeric parameters for local analytic and error views.
- `comparison.MatchedFields(results).metrics(field, frame)` returns full-domain norms and pairwise distances at one instant. Pass `analytic={}` through a named dictionary to collect analytic errors in the same quadrature pass. Native polynomial integration and visualization have independent resolutions. Errors against an analytic solution, differences between methods, a DPG residual and a linear residual measure different quantities. Execution success leaves validation unverified.
