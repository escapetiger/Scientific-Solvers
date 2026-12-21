# PDEBench catalogue and input guide

Start with [Benchmarks](workspaces.md#run-a-first-benchmark) or [command examples](COMMANDS.md). The [upstream download index](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_download/pdebench_data_urls.csv) at `4ff3e3a4aa1561721b5571fa3a048a0a463e0568` is the inventory. The [PDEBench paper, Appendix D](https://arxiv.org/pdf/2210.07182) and [generator sources](https://github.com/pdebench/PDEBench/tree/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_gen) inform the equations, units, defaults and storage conventions.

The 375 published paths span 11 categories and 85 distinct model keys. Filenames and paths identify 57 training files and 41 test files. The other 277 have no explicit split label in the index. Multiple files can contain the same physics. The filename chooses a preset, including the boundary and physical coefficients. A generated realization has its own seed. Selecting a file never silently substitutes a local dataset or a trained model.

## Equations and defaults

Each row supports continuous and discontinuous finite elements with a configurable polynomial degree, a configurable neural operator and neural-operator elements. CG and DG default to degree one for benchmark studies. Choose **Basics** for [controlled algorithm checks](finite-elements.md#equation-libraries) including analytic errors and observed convergence. A neural prediction requires matching fitted weights. Both structured and unstructured meshes expose actual segment, triangle or tetrahedron connectivity. The numerical methods, artificial dissipation and neural approximations are described in [the architecture guide](architecture/overview.md). Small development grids can have large errors. Consult the [per-field comparisons](reports/pdebench.md).

| Family | Files | Keys | Default space and time | Default boundary | Result components |
| --- | ---: | ---: | --- | --- | --- |
| `advection` | 8 | 8 | [0,1], T = 2 | periodic | u |
| `burgers` | 12 | 12 | [0,1], T = 2 | periodic | u |
| `1d_reacdiff` | 36 | 20 | [0,1], T = 1 | periodic | u |
| `diff_sorp` | 1 | 1 | [0,1], T = 500 | fixed inlet and Robin outlet | concentration |
| `1d_cfd` | 12 | 12 | [−1,1], T = 1 | periodic | density, vx, pressure |
| `darcy` | 5 | 5 | [0,1]², steady | fixed pressure | pressure |
| `2d_reacdiff` | 1 | 1 | [−1,1]², T = 5 | insulated | u, v |
| `swe` | 1 | 1 | [−2.5,2.5]², T = 1 | outflow | height, vx, vy |
| `ns_incom` | 274 | 1 | [0,1]², T = 5 | no slip | vx, vy, tracer, pressure |
| `2d_cfd` | 17 | 17 | [0,1]², T = 1 | periodic | density, vx, vy, pressure |
| `3d_cfd` | 8 | 7 | [0,1]³, T = 1 | periodic | density, vx, vy, vz, pressure |

### Physical parameters and variants

- **Transport.** Advection solves uₜ + β uₓ = 0. Published β values are 0.1, 0.2, 0.4, 0.7, 1, 2, 4 and 7. Burgers solves uₜ + (u²/2)ₓ = (ν/π) uₓₓ. Its 12 ν values span 0.001 to 4. Both offer sine series, a sine wave, Gaussian or constant inputs.
- **Scalar reaction and diffusion.** The equation is uₜ = ν uₓₓ + ρu(1 − u). Sixteen training and twenty test filenames use ρ in {1, 2, 5, 10}, with ν in {0.5, 1, 2, 5, 10}. The ν = 10 cases occur only in the test list. A generated field lies in [0,1].
- **Sorption.** The equation is R(c)cₜ = D cₓₓ, with R(c) = 1 + (1 − ϕ)ρₛ `k_f n_f` (c + ε)^(`n_f` − 1)/ϕ for nonnegative concentration. The implementation uses ε = 10⁻⁶. D = 0.0005, ϕ = 0.29, ρₛ = 2880, `k_f` = 0.00035 and `n_f` = 0.874. The inlet value defaults to one. The outlet uses D∂ₙc + c = 0.
- **Darcy.** Solve −∇·(a∇p) = β with prescribed boundary pressure, initially zero. The five source values are 0.01, 0.1, 1, 10 and 100. Generated fields use positive binary, layered or constant permeability. The input coefficient occupies cells. The pressure field retains native coefficients, including both DG traces.
- **Two-species reaction and diffusion.** The FitzHugh–Nagumo system uses uₜ = Dᵤ Δu + u − u³ − v − k and vₜ = Dᵥ Δv + u − v. The respective diffusivities are 0.001 and 0.005 with k = 0.005. Choose noise, spots or constant initial values.
- **Shallow water.** Evolve height h and momentum h v on a flat bed with hydrostatic pressure gh²/2. The radial dam starts at rest with an inner height of two, an outer height of one, g = 1 and radius 0.5. A mesh must resolve the interior of the dam. Wet states are required.
- **Incompressible flow.** Evolve velocity and a passive tracer with viscosity 0.01, an incompressibility constraint and tracer-weighted forcing. The 274 published shards have indices 0 through 274 except 49. The file timestamps run from 0 to 4.995 in the checked shard, with a nominal duration of 5. Pressure is a computed constraint variable. It is absent from the source observations.
- **Compressible flow.** Evolve mass, momentum and total energy of an ideal gas. The kinematic coefficients `eta` and `zeta` enter the density-weighted [directional flux](architecture/overview.md#viscous-gas-flux) used by the published generator. The default heat-capacity ratio is 5/3. The Mach setting controls generated initial states. One-dimensional presets cover random periodic and transmissive states, a random shock and seven Sod problems. Sod horizons in file order are 0.4, 0.15, 0.012, 0.035, 0.012, 2 and 2. Two-dimensional presets include random flow, turbulence, a four-quadrant shock, the hydrodynamic Orszag–Tang velocity pattern and seven Kelvin–Helmholtz shear cases. Shear runs to T = 5 with periodic x and open y. Three-dimensional presets include random flow, turbulence and a blast on [−1,1]³ to T = 0.5. The turbulence training file with Mach one and the matching test configuration share physics.

The generated profiles are independent implementations for development and controlled trials. Random gas profiles use positive density and pressure offsets. In two and three dimensions they vary mean density and temperature between 0.1 and 10 and scale RMS velocity with the requested Mach number. Turbulent profiles use projected Fourier modes. The [upstream initializers](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_gen/data_gen_NLE/utils.py) inform those ranges. Generator versions, random fields, resolution, numerical dissipation and floating-point precision affect the stored data. Use the actual file's initial data for a particular realization. No bitwise equivalence to the upstream simulator is assumed.

## Mesh exchange

The supported PDEBench domains are intervals, rectangles and rectangular boxes aligned with the coordinate axes. Mesh coordinates must span the specified domain exactly. Periodic faces must have the same triangulation after translation. Boundary tags follow the box faces. The mesh checks include positive measures, total volume, incident facets and opposite periodic nodes.

- Structured grids use a tensor product of axes with a common simplex split. Nonuniform knot spacing is allowed. A two-dimensional rectangle generates two triangles and a three-dimensional box generates six tetrahedra.
- Unstructured grids can have different connectivity and nonuniform element sizes. Use `make_mesh(..., kind="unstructured", seed=...)` for a reproducible mesh or supply your own conforming vertices and simplices.
- Use `Mesh.read(path)` or `--mesh-file` for JSON or an external meshio file. External linear segments, triangles and tetrahedra retain their original ordering. Cartesian quads and hexahedra are recognized by connectivity and coordinates and split in source cell order. Each split uses coordinate permutations from the low to the high corner. Fields or boundary tags attached to another format are not imported. Curved cells, mixed top-dimensional cell types and arbitrary non-box domains are outside this model.

```python
from scientific_solvers import Mesh, Problem, make_mesh, solve

p = Problem("darcy")
mesh = make_mesh(p.bounds, (10, 14), kind="unstructured", seed=12)
mesh.write("mesh.json")
restored = Mesh.read("mesh.json")
assert restored.fingerprint == mesh.fingerprint
result = solve(p, restored, method="dg")
```

JSON uses `points` with shape [vertices, dimension], `cells` with shape [elements, dimension + 1] and optional `kind`. Missing `kind` means `unstructured`. Node and cell indices start at zero. In **Solver setup**, use **Import JSON** for this file. **Save mesh** writes the displayed coarse grid. Use **Save setup** to preserve an accompanying NOEM selection. Replacing a mesh clears old cell assignments. All methods use the same physical cell complex, with local refinement in NOEM.

### Interactive limits and refinement

Choose at least two intervals per generated axis. A generated workbench grid has at most 60,000 coarse simplices and 50,000 points. Imported grids allow up to 80,000 simplices and 50,000 points. A selected NOEM layout must remain within 80,000 refined cells. The initial viewer check limits coarse vertex entries to 40,000 in 1D and 2D and 5,000 in 3D. A simplex DG cell contributes one entry per local vertex. [Further limits](finite-elements.md#study-settings) account for native polynomial coefficients, local blocks, quadrature and comparison data. NOEM contributes two additional private entries per selected cell. Each method can save up to two million scalar values per case, with at most 201 frames. Sweeps accept two to 24 values. The default step budget is 50,000 per transient solve.

The browser is suitable for setup, coarse trials and inspection. To assess a result, keep the same physical problem and realization, increase resolution and reduce the step bound. Monitor an observable such as mass, a probe away from discontinuities or a field difference on common coordinates. A finer internal step does not compensate for unresolved spatial variation. The Python and CLI paths support larger meshes, subject to available memory, time and the configured step budget. Sparse direct solvers in 3D can require much more memory than the raw field.

## Comparing methods

The [Operators workspace](operators.md) supports this catalogue's eleven families. It separates generated supervision, the explicitly marked training files, user-partitioned trajectories and input-only queries. A saved operator can be selected by fingerprint for any compatible simulation. The benchmark catalogue uses both default and trained versions. It also accepts [orchestrators](workspaces.md#compose-and-inspect-a-strategy). **+ Add version** compares same-physics weights and **+ Add variant** compares two settings of a strategy. Saved schemes and strategies are available under **Add from library**. Choose a reference before running. The score table uses the final frame. Changing the plotting baseline or requesting a later archive comparison has no effect on that score.

The four common choices are `cg`, `dg`, `neural` and `noem`. **Select standard four** chooses one of each. In **Setup**, choose the formulation and polynomial degree for each FEM row. For advection, the CG group includes Galerkin and SUPG. The DG group includes upwind and central fluxes, starting at degree zero. Darcy supports the [steady scalar formulations](finite-elements.md#method-selection). For periodic Burgers, compare the default graph scheme with the smooth Galerkin scheme on a sufficiently resolved input. The graph scheme also accepts outflow boundaries.

All degrees start from the same benchmark samples. Continuous and discontinuous high-order FEM preserve the piecewise-linear input by polynomial elevation. Cell-constant transport uses cell averages. The Darcy coefficient stays constant on each input simplex, including inside Cartesian elements. A larger trial space cannot reconstruct frequencies absent from the source mesh. Shocks, limiting, graph stabilization and time discretization can dominate the measured error. Use [the current verification data](reports/basics.md) to interpret what was tested.

At **Benchmarks → Participants**, use **Compare methods** to select two to four runs. Use **+ Add order** to include several degrees of one formulation. **Single method** returns to the first selection. All choices use the same physical parameters, input fields, coarse mesh and saved times. A generated realization has one seed. An HDF5 query uses one sample and one transfer rule. **Setup** shows the NOEM cell selector and model checks only when applicable. A neural operator needs matching weights for each set of physical conditions. Numerical methods choose their own stable steps within the common time step bound.

**Run benchmark** starts the methods together. A sweep processes the parameter values in order, giving at most 24 cases and 96 results. The solver limits above apply per method. Memory, CPU time and disk usage can increase with every selected method. A run time includes contention with the other methods. It is unsuitable for an isolated speed comparison.

| Control | What to read |
| --- | --- |
| **Fields** | One set of axes for 1D curves. One shared color scale for the 2D fields or the selected 3D sections. Choose the same field and instant for all methods. |
| **Differences** | Each visible field minus the selected baseline. Positive values are above the baseline. The scale is symmetric about zero. |
| **Baseline** | Continuous FEM initially, when selected. Otherwise the first method. Switching the baseline updates the display and metrics without another solve. |
| **Case** | Switch between parameter values, generated seeds or file samples. A failed case retains its status. |
| **Method summary** | Solver time, time steps, spatial degrees of freedom, field L² norm, absolute L² distance and distance divided by the baseline norm. A zero denominator gives a dash and an empty CSV cell. |
| **Zoom** | Wheel, pinch, use the buttons or drag a box with Shift. All panels share the window. Save the visible figure or reset to the full domain. See the [zoom guide](finite-elements.md#zoom-and-inspect). |
| **Inspect** | The individual result on its original mesh. Open its probes, values and exports. **Comparison** returns to the shared chart. |

Move over a plot to sample all displayed fields at the same physical point. Click to pin and click again to release. The mesh toggle shows the common comparison cells. When NOEM is present the charts use its refined partition. Each coarse polynomial is evaluated on the children of its own simplex. A DG jump retains its two traces. A point on a shared face shows the trace of the indicated cell. The cell ID on the chart belongs to the comparison partition.

The spatial L² values integrate the selected component over the full domain at the displayed time, including for a 3D slice. The shared scale uses the full field at that instant. **Differences** measures disagreement with a user-selected baseline. The separate **CG comparison** in single-method runs solves on the original result mesh, including both private NOEM vertices, and aggregates over saved times. For an independent measurement, open **Inspect** and explicitly request a PDEBench observation where available.

**Save figure** writes the displayed comparison to a PNG. **Save CSV** records the equation family, case number, sweep parameter and value if present, frame index, time, field and baseline with one row per completed method and degree. The `norm` and `gap` columns are spatial L² values. The `relative` column is a ratio. **Download ZIP** includes setup JSON, a run summary and an NPZ per completed solve. A stopped or partly failed case opens a chart for two or more completed methods and the individual viewer for one. **Runs** stores at most 20 jobs until server shutdown. Export before closing.

## Find a case

```python
from scientific_solvers import EQUATIONS, PRESETS, Problem

for name, item in PRESETS.items():
    if item.family == "2d_cfd" and item.profile == "kelvin_helmholtz":
        print(item.relative_path, item.split, dict(item.parameters))
p = Problem.from_filename("KH_M01_dk10_Re1e3.hdf5")
print(p.to_dict(), p.resolution, p.periodic)
```

`Problem(family, preset=..., parameters=..., bounds=..., end=...)` applies overrides after the preset. The filename remains provenance. In the workbench, use the preset filter for large families. Type part of a filename and press Enter to select a unique match. The [catalogue implementation](../src/scientific_solvers/catalog.py) and [inventory test](../tests/test_catalog.py) contain the exact spelling and independent content digests. Split labels reflect the index directory where supplied. An unspecified split does not grant training or evaluation permission.

## Load a local sample

Follow the [official instructions](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_download/README.md) to obtain the files you are authorized to use. Check the upstream digests on complete local copies. Point `serve --data-dir` at the top-level download directory or a flat directory of named files. The workbench looks for an exact filename first, then the official relative path. It skips symbolic links in that lookup. Select **Use local HDF5 inputs** and a zero-based sample number. The file supplies initial conditions, forcing or material coefficients. Sweeps then vary PDE parameters.

```python
from pathlib import Path
from scientific_solvers import PRESETS, Problem, make_mesh, solve
from scientific_solvers.pdebench import measure_transfer, read_inputs, read_frame
from scientific_solvers.comparison import compare_frame

name = "1D_Advection_Sols_beta0.1.hdf5"
path = Path("data") / PRESETS[name].relative_path
p = Problem.from_filename(name)
mesh = make_mesh(p.bounds, 96, kind="unstructured", seed=5)
print(measure_transfer(path, p, mesh, sample=0)["errors"])
query = read_inputs(path, p, mesh, sample=0)
result = solve(p, mesh, method="dg", inputs=query)
observed = read_frame(path, sample=0, frame=-1)
print(compare_frame(result, observed, frame=None))
```

`read_inputs` opens HDF5 read-only and slices a single initial sample or the Darcy coefficient. It requires the requested physical box to match the axes within the cell margin. The solver receives an `Inputs` object and has no path to evaluation labels. `read_frame` is a separate offline operation for a chosen observation. `compare_frame` checks the family and physical time, allows timestamp roundoff, intersects available fields and evaluates spatial L² differences against the observed P1 interpolant. Here `frame=None` interpolates the saved prediction to the timestamp when it falls between frames. The caller chooses the matching sample. Never use a final evaluation frame for model fitting or runtime selection.

| Layout | Data selection and axes |
| --- | --- |
| `tensor` | Advection, Burgers and scalar reaction–diffusion use sample, time, x. Read the stored array's frame count. A coordinate vector can contain an extra time. |
| `density`, `pressure`, `Vx`, `Vy`, `Vz` | Compressible flow uses sample, time and the active spatial axes, or time and space for single runs such as Sod. |
| `nu` and `tensor` | Darcy requires only `nu` for solving. Pressure from `tensor` is available for a separate offline comparison. |
| Sample groups with `data` and `grid` | Diffusion–sorption, two-species reaction and shallow water use a group such as `0000`. Convert the two-species generator's y,x order to x,y. The radial dam file supplies height. Initialize velocity to zero only for the input at rest. |
| `velocity`, `particles`, `force`, `t` | Incompressible flow has two velocity components, a scalar tracer, a static two-component force and per-sample times. Infer cell centers on the unit square. |

A `Frame` uses x, y, z axis order and immutable CPU binary64 arrays. Use `stride=` for spatial subsampling of observations. Periodic interpolation wraps the physical box. At nonperiodic walls it extends the nearest center value. Darcy permeability uses nearest-neighbor sampling at mesh centroids. Transient input fields use linear interpolation at mesh vertices by default.

### Transferring fine initial data

If a transient file contains much finer structure than the solver mesh, enable **Project initial fields onto the mesh** in Physics. The equivalent options are `read_inputs(path, problem, mesh, sample=0, project=True)` and `--project-input` with `--input`. The [lumped P1 projection](architecture/overview.md#archive-transfer) averages file values over each test function's support. Gas and water are projected in conserved variables. This can reduce aliasing while smoothing sharp features. It requires a file sample in the support of every mesh vertex. Use point interpolation for sparse data. No automatic change occurs when samples are missing.

Choose **Check transfer** in **Solver setup** before running. The check is available when using a local sample. It reconstructs the transferred input at the original file coordinates and reports RMSE, input RMS and their ratio per channel. A zero input norm gives an undefined ratio. For a sweep it uses the first case. Changing the mesh clears the measurement. The Python equivalent is `measure_transfer(path, p, mesh, sample=0, project=True)` for projection and `measure_transfer(path, p, mesh, sample=0)` for interpolation.

This measures the mesh representation of the primitive inputs before any evolution, pressure constraint or boundary update. It includes a prescribed force and omits channels absent in the file. The radial dam provides only height. Darcy uses the piecewise constant coefficient, averaging all incident cell values at shared samples. The check reads no pressure target or later frame. NOEM's private vertices prolong the input from the coarse representation. To compare both transfers, keep the same input sample and mesh. Then check time evolution separately. See the [velocity measurements](reports/pdebench.md#velocity-under-refinement).

### Compare a saved prediction

In Benchmarks, select an available preset and enable **Use local HDF5 inputs** under **Protocol**. After solving, open **Scores → Compare with a PDEBench file** for all eligible participants or **Inspect** one field. Under **PDEBench observation**, leave the frame index blank for the last stored field or enter a zero-based index. Choose **Compare** and then **Save comparison**. This request is independent of the optional CG comparison. A changed input, changed physical preset or out-of-interval observation cannot supply this comparison.

When `read_inputs` supplies the query, NPZ and workbench JSON results include `input_sample`, `input_transfer` and `input_sha256` in the diagnostics. The digest covers the family, sample, initial time, axes and canonical binary64 input fields before interpolation or projection. No target, local path or full trajectory enters it. `compare_file` rechecks that initial sample before reading the requested observation. A saved result cannot silently change sample number. When passing a frame directly to `compare_frame` or `compare_grid`, the caller remains responsible for field provenance. These functions check a recorded sample number but cannot access the original source.

In Python, `read_frame(path, sample=0, frame=-1)` selects the final stored field even if the coordinate array has another time. Pass `frame=None` to `compare_frame(result, observed, frame=None)` to linearly interpolate the prediction between two saved times. The default compares to the final saved solution frame and requires the same time. `compare_file(result, path, sample=0)` reads one final observation and reports the frame indices and interpolation weight. Only the prediction can be interpolated in time. No extrapolation occurs. The CLI exposes this after solving via `--observe` or `--observe FRAME`. Review the [comparison commands](COMMANDS.md).

### Two comparison grids

The workbench displays **Archive grid** first. For each channel `archive_errors` gives the root mean square error (RMSE), RMS of the observed channel and their ratio over all recorded points at that time. The metric equally weights the individual stored values. Choose **Compare on the solver mesh** for `errors`. This second measurement interpolates the observation to the solver vertices and integrates the difference between the native prediction and this piecewise-linear observation over the mesh. A coarse mesh can miss features in the file. The two measurements use the same time but may differ considerably in space. A zero denominator gives a null ratio.

Use `scientific_solvers.comparison.compare_grid` and `compare_frame` separately in Python, or `compare_file` to get both from one read. For an observation `obs`, `solution.on_grid(obs.axes, frame=-1)` samples a specific saved field on those coordinates regardless of the observation time. For time matching use the comparison functions. Output ordering is x, y, z, component with unused spatial axes omitted. An interface point uses the arithmetic mean of incident DG traces. For a specific side use `solution.at(point, cell=index)`. This example samples a computed pressure on an independent grid.

```python
import numpy as np
from scientific_solvers import Problem, make_mesh, solve

p = Problem("darcy")
m = make_mesh(p.bounds, 12, kind="unstructured")
result = solve(p, m, method="dg")
axes = (np.linspace(0, 1, 101), np.linspace(0, 1, 71))
pressure = result.on_grid(axes)[..., result.fields.index("pressure")]
assert pressure.shape == (101, 71)
```

### Interpretation of reference data

A dataset observation and the solution of the mathematical PDE can differ. The upstream project has open reports on [reaction–diffusion stagnation](https://github.com/pdebench/PDEBench/issues/94) and [Darcy targets for repeated permeability fields](https://github.com/pdebench/PDEBench/issues/102). These are reports by contributors. The [local experiments](reports/pdebench.md) identify large mismatches in two sample-zero fields. Their precise causes remain unresolved. No fitted correction or automatic substitution uses those reference values.
