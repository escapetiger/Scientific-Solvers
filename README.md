# Scientific Solvers

Build a finite element scheme, generate training trajectories, fit a neural operator and evaluate combinations on the same PDE input. The [four workspaces](docs/workspaces.md) share a Python package, local method and model libraries, and structured and unstructured meshes.

| Open on the local server | Start here to | Reuse the result |
| --- | --- | --- |
| [Schemes](http://127.0.0.1:8765/#schemes) | Verify a classical method on 19 [Basics](docs/finite-elements.md) models or simulate one of 11 application equations | Generate operator data, save a method or supply the classical component of a strategy |
| [Operators](http://127.0.0.1:8765/#operators) | [Compose, train, validate and run](docs/operators.md) field operators | Select an exact version for a strategy or benchmark |
| [Orchestrators](http://127.0.0.1:8765/#orchestrators) | Route a query, check agreement between two solvers or assemble a regional NOEM solution | Inspect the choice and cost, save the strategy and compare it with other participants |
| [Benchmarks](http://127.0.0.1:8765/#benchmarks) | Run analytic cases or choose from 375 [PDEBench](docs/pdebench.md) presets | Compare fields, coverage, cost and error or agreement under one declared protocol |

![The Chinese view of Schemes beside the advection field](docs/reports/workspaces-zh.png)

## Start

In the existing Python 3.14 environment, run from the checkout.

```sh
PYTHONPATH=src python -m scientific_solvers serve
```

Open [Scientific Solvers](http://127.0.0.1:8765/). The [language control](docs/workspaces.md#language-and-search) switches between Simplified Chinese and [English](docs/reports/workspaces-en.png). Choose **EN** for English or the button to its left for Chinese. Chinese is the default. The browser remembers the selection when storage is available. You can switch while solving or training and search equations in either language.

To try a benchmark without fitting a model or downloading data, choose **Open** and select [benchmark-advection.json](examples/benchmark-advection.json). Review the protocol, then choose **Run → Run benchmark**. Compare CG, DG and NOEM on two generated inputs. The initial scores are differences from a common first-order CG calculation. Use analytic cases to measure error against an exact solution.

**Save setup** exports a reusable JSON file. **Open** also accepts results for read-only inspection. Each workspace keeps its draft while you switch tabs. **Runs** retains the last 20 simulation jobs in the running server. Download results before closing it. Named schemes, strategies, generated datasets and operator experiments persist in the models directory.

For an end-to-end Python walkthrough with the optional training dependency, run `PYTHONPATH=src python -B examples/workspaces.py`. The [script](examples/workspaces.py) creates a small temporary library, generates DG data, trains and validates an operator, then benchmarks both components and two strategies. It leaves your normal library untouched.

The Python package uses NumPy and SciPy. Optional extras are `data` for HDF5, `mesh` for external meshes and VTU, and `train` for fitting field operators with PyTorch. Model inference and neural-element fitting work without PyTorch. The repository has one build at its root. With an installed wheel, use `scientific-solvers` or `python -m scientific_solvers`.

## Check a method on Basics

1. Open [advection-convergence.json](examples/advection-convergence.json) in the workbench, or choose **Basics → Linear advection → 1D**. The default profile translates around a periodic interval.
2. In **Method**, choose **Compare methods**. Use **+ Add order** to compare more than one degree of the same method. For instance, compare CG at degrees 2 and 3 with upwind DG at degrees 1 and 3.
3. In **Solver setup**, start with four intervals and enable **Convergence study** with four mesh levels. In **Run**, select **Run convergence study**.
4. The table shows final spatial L² errors and observed orders. Select a level to see the corresponding fields, choose **Error** to compare against the analytic solution and move the time slider. **Save SVG** exports the convergence plot. **Download ZIP** includes `convergence.csv` and every completed NPZ.
5. Choose **Apply to PDEBench** to reuse the FEM settings and base grid for benchmark advection. Review the new physics and optionally select a preset. **Check in Basics** takes the reverse direction. Both actions also work for the paired Burgers models and for 2D Poisson and Darcy.

![Four polynomial orders compared over four mesh levels with measured errors](docs/reports/basics-convergence.png)

To keep the mesh fixed, open [advection-degrees.json](examples/advection-degrees.json) or choose **Convergence study → Raise degree**. Select two to eight degrees to compare error and cost in degrees of freedom. On this six-cell unstructured interval, increasing the degree from 1 to 8 reduced the final DG error from about 0.116 to 3.27 × 10⁻¹⁰. The [verification record](docs/reports/basics.md) describes the input and time scheme.

![CG and DG error at degrees 1, 2, 4, 6 and 8 on the same irregular mesh](docs/reports/basics-degrees.png)

Reproduce the studies from a terminal with new output paths.

```sh
export PYTHONPATH=src
python -B -m scientific_solvers study examples/advection-convergence.json --output rates.zip
python -B -m scientific_solvers study examples/advection-degrees.json --output degrees.zip
python -B -m scientific_solvers study examples/advection-convergence.json --paired 1D_Advection_Sols_beta0.1.hdf5 --output benchmark.zip
```

```python
from scientific_solvers import (
    Problem,
    compare_analytic,
    make_mesh,
    method_groups,
    solve,
)

from scientific_solvers.workbench import save_view

p = Problem("advection_2d", parameters={"vx": 0.8, "vy": -0.3})
m = make_mesh(p.bounds, 8, kind="unstructured")
print(method_groups(p.family))
for order in (1, 2, 3, 4):
    u = solve(p, m, method="dg", degree=order)
    print(order, u.at([0.3, 0.6]), compare_analytic(u))
save_view(u, "advection-view.json")  # Inspect later with Open in the workbench.
```

Try [nonlinear Burgers](examples/burgers-convergence.json), a [Poisson comparison](examples/poisson-comparison.json), [local refinement](examples/poisson-adaptive.json) or [a wave](examples/wave-comparison.json). The [finite element guide](docs/finite-elements.md) explains the formulations, preconditions and implementation limits. Run [examples/finite_elements.py](examples/finite_elements.py) to assemble custom boundary conditions, reconstruct a flux, refine a mesh and use a rational spline patch.

![Signed errors of CG and two DG orders against the exact two-dimensional translation](docs/reports/basics-errors.png)

Use **+** and **−**, the wheel or pinch to zoom. Drag to pan, or hold **Shift** and drag a box. Click to pin a point and use **Reset**, **0** or double-click to return to the whole domain. **Save figure** preserves the current view. The downloaded solution still covers the full domain. See the [zoom guide](docs/finite-elements.md#zoom-and-inspect) for slices, surfaces and **Fit Y**.

## Compare methods

1. In **Benchmarks**, choose **PDEBench → Burgers**. Select inputs and a reference under **Protocol**. At **Participants**, select **Compare methods** and choose two to four runs. Use **Add from library** to include a saved scheme or strategy.
2. Under **Setup**, choose a common mesh. Choose the formulation and degree for each FEM participant. Select the cells to enrich for NOEM. For a field operator or strategy, select compatible weights or use **Train in Operators**. The time step bound applies to FEM and NOEM.
3. Choose **Run benchmark**. Each method has its own progress indicator. **Stop** ends the group and keeps the fields already saved. **Scores CSV** exports measurements, routing decisions and status, including missing outcomes.
4. Results open on the final frame. Play the synchronized curves, maps or slices. Choose **Differences** and change **Baseline** to see a signed difference for each other method. Click a plot to pin a common probe. **Inspect** shows one original field. **Save figure**, **Save CSV** and **Download ZIP** export the chart, displayed metrics and completed solutions.

A sweep runs the selected methods together for each parameter value. Use **Case** to switch values. See the [comparison guide](docs/pdebench.md#comparing-methods) for the numerical conventions and [verification report](docs/reports/basics.md) for coverage and measured accuracy.

![Four methods solving the same Darcy problem with a shared pressure scale and linked point values](docs/reports/basics-application.png)

## Solve and observe

```python
from scientific_solvers import Problem, make_mesh, solve

problem = Problem("advection", profile="sine", parameters={"beta": 0.4}, end=0.25)
mesh = make_mesh(problem.bounds, 64, kind="unstructured", seed=3)
field = solve(problem, mesh, method="dg", degree=3, frames=11)
print(field.times, field.integral("u"), field.at([0.245]))
field.save("advection.npz")
```

Values have shape `[frame, node, component]`. DG retains the separate local vertices of every cell. High-order solutions also carry native coefficients. Use `field.finite_element()` to recover the basis and the full high-order field. Choose `cell=` at a discontinuity. `Solution.load(path)` restores the data-only NPZ. `field.write_vtu(path)` writes the chosen frame with its real connectivity. The workbench exports JSON and CSV. For a sweep, download one ZIP containing the setup, run summary and every completed NPZ.

## Reuse a mesh

In **Solver setup**, use **Save mesh** or **Import JSON** to exchange the coarse mesh with Python or the CLI. Mesh JSON stores points and zero-based simplex indices. Import preserves cell order for region selection. For external files, `Mesh.read("grid.vtu")` uses the optional `meshio` integration. It accepts linear simplices and splits Cartesian quadrilaterals or hexahedra into simplices. See the [mesh guide](docs/pdebench.md#mesh-exchange) for domain and periodicity requirements.

## Replace a finite element region with a local neural operator

```python
import numpy as np
from scientific_solvers import Problem, fit_element, make_mesh, solve

operator = fit_element()
p = Problem("darcy", parameters={"beta": 2.0})
grid = make_mesh(p.bounds, (20, 16), kind="unstructured")
cells = np.flatnonzero(grid.centers[:, 0] < 0.5)
r = solve(p, grid, method="noem", operator=operator, elements=cells)
print(r.diagnostics, r.at([0.4, 0.5]))
```

The reusable local operator reconstructs two private nodes per selected simplex. The global Galerkin solve shares the entire exterior trace. Use `--compare` for a separate continuous P1 solve on the identical refined mesh. The workbench keeps the main solution if you stop the comparison. [Specialized line, patch and perforated-plate examples](docs/architecture/noem.md) remain available for the original NOEM experiments.

## Develop an operator

1. In **Operators**, open [operator-advection.json](examples/operator-advection.json). **Architecture** shows how two Fourier blocks and one graph block map the input to five predicted times. Change a block, activation or skip weight to see the parameter count update.
2. **Training setup** chooses the dataset, mesh, optimizer, schedule, seeds and device. The example uses the exact periodic translation of each piecewise-linear input and needs no downloaded data. Select **Review training** and **Start training**. The curves include epoch zero. You can pause, resume or stop.
3. Choose **Evaluate model**. **Inference only** takes an unlabeled input. **Validation** tests in-distribution (ID) and shifted (OOD) development samples. Set optional error limits, compare matched trials and inspect prediction and signed error. **Fine-tune weights** starts a new trial from the best or latest checkpoint.
4. When ready, use **Finalize** to lock the model and test protocol before either independent partition is read. Save the ZIP and review cleanup. **Use in Orchestrators** and **Evaluate in Benchmarks** pin a version. You can also reuse a trial checkpoint before final testing.

![Learning curves for the three-block advection example](docs/reports/operators-history.png)

See the [operator guide](docs/operators.md) for Python, CLI and local datasets and the [verification record](docs/reports/operators.md) for measured errors and limitations.

## Parameterized Poisson, heat and transport

The [worked example](examples/parameterized.py) runs two rectangular P1 problems and a signed periodic DG problem with NumPy and SciPy. It can also reload three small learned operators. The [accuracy guide](docs/response.md) covers the API, measured continuous errors, numerical controls and limits of these smooth families.

```sh
PYTHONPATH=src python -B -m examples.parameterized
```

## Quick Fourier fit

```sh
PYTHONPATH=src python -m scientific_solvers train burgers --samples 128 --model outputs/burgers.npz
PYTHONPATH=src python -m scientific_solvers solve burgers --method neural --mesh unstructured --model outputs/burgers.npz --compare
```

Training generates independent continuous FEM solutions. To prepare all 85 physics configurations in a checkout, see the [operator preparation commands](docs/COMMANDS.md#operator-preparation-and-verification). The Fourier network integrates spatial modes with mesh quadrature and predicts a fixed time horizon. Inference checks the physical configuration. Changing mesh or realization preserves the model key. The server also supports training missing models on CPU. Learned weights and datasets stay local. An execution success carries no accuracy certificate.

## PDEBench coverage

The [pinned upstream index](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_download/pdebench_data_urls.csv) identifies 375 files in 11 categories. These map to 85 distinct physical configurations. Use `list` to inspect families and `list 2d_cfd` to see exact filenames. A preset selects the equations and parameters. Generated inputs are independent realizations. To use official data, supply a local file with `--input` or start the workbench with `--data-dir` pointing to the dataset directory. For a local sample, use **Check transfer** in **Solver setup** to see how closely the mesh represents each input before solving. To compare a completed run with a stored field, use **PDEBench observation** in Results or add `--observe` to the solve command. The simulation reader opens a target only on this separate request. The optional [supervised training workflow](docs/operators.md#data-sources) reads labels from designated training archives. Results include RMSE on the original file coordinates and a separate L² difference on the finite element mesh. Use `field.on_grid(axes)` for [sampling at your own coordinates](docs/pdebench.md#two-comparison-grids).

The default grids favor interactive runs. The [measured errors](docs/reports/pdebench.md) include large velocity differences for some gas flows and large pressure differences for the incompressible neural operator. Check mesh refinement and a separate control before relying on those fields.

See [equations and data](docs/pdebench.md), [numerical design](docs/architecture/overview.md), [commands](docs/COMMANDS.md), [verification](docs/reports/basics.md) and [the development handoff](docs/tasks/workspaces.md). The separate historical study remains bound to its original source revision. See `docs/OS.md` in a full checkout.
