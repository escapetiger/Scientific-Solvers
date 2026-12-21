# Parameterized Poisson, heat and transport

The [worked example](../examples/parameterized.py) solves three smooth, linear problems with different material coefficients, lengths and data. A small fitted model maps a frequency in physical units to its response. One set of weights can act on several meshes. Use the same physical time and field representation when comparing results.

## Run the examples

Use Python 3.14, NumPy and SciPy in the [toolbox environment](COMMANDS.md#run-the-toolbox). From a checkout or unpacked source distribution run

```sh
export PYTHONPATH=src
python -B -m examples.parameterized
```

This computes all three finite element controls, including a discontinuous linear transport solution reported as 512 cell averages. The local demonstration archive includes a `fit/` directory with three selected checkpoints. From the extracted archive or with `FIT` set to that directory, use

```sh
python -B -m examples.parameterized --fit "$FIT" --save fields.npz
```

Use a fresh filename. Each output is a float64 array named by family and method, for example `heat_fem` or `heat_neural`. Poisson has one frame. The four heat and transport frames use `times` in the archive. Reshape each rectangular frame to `(33, 33)` in x-major order. Transport values are averages over consecutive equal cells on the physical period. The printed maximum absolute differences compare two methods. A reference solution is needed for measured accuracy.

## Fit and reuse a model

Use only paired training modes with nonzero input. Divide the output mode by the input mode. Keep a separate validation set for architecture selection. The example below uses exact short-step training gains to illustrate the array layout. The study derives gains from independent training fields.

```python
import numpy as np
from scientific_solvers import SpectralResponse, fit_response
from scientific_solvers.neural.propagation import dirichlet

z = np.linspace(0.01, 0.5, 160)
heat = fit_response("heat", z, np.exp(-z)[:, None], width=12)
data = heat.to_bytes()
loaded = SpectralResponse.from_bytes(data, sha256=heat.fingerprint)
axis = np.linspace(0, 1, 33)
initial = 0.25 + np.outer(np.sin(np.pi * axis), np.sin(np.pi * axis))
initial[[0, -1]] = 0.25
initial[:, [0, -1]] = 0.25
field = dirichlet(
    loaded,
    initial,
    kappa=0.15,
    lengths=(1.25, 1.0),
    trace=0.25,
    times=[0.0, 0.0625, 0.125, 0.25],
)
assert field.shape == (4, 33, 33)
```

Pass a trusted digest when loading a saved response. The checkpoint stores only versioned numeric JSON. The hidden slopes and centers are chosen by seed. The output layer uses least squares. The public methods allocate fresh NumPy CPU float64 arrays, with complex128 Fourier intermediates. They have no device transfer, autograd or optional training framework dependency.

| Problem | Argument for each row | Measured gain shape | Input to the propagation routine |
| --- | --- | --- | --- |
| Poisson | κλ > 0 | (N, 1) | `dirichlet` reads interior forcing samples. Omit times. |
| Heat | 0 < κλt ≤ 1/2 for training | (N, 1) | `dirichlet` reads initial temperatures with the prescribed constant trace. The source is zero. |
| Periodic transport | 0 < ∣mct/L∣ ≤ 1/4 for training | (N, 2) | `transport_cells` reads cell averages. `transport_p1` reads continuous piecewise linear nodal coefficients. |

Rectangle modes have λ = π²[(m/Lx)² + (n/Ly)²]. On the line, m is a positive Fourier index, c is the signed speed and L is the period. Complex channels use the real and imaginary parts of the multiplier acting on the positive-frequency NumPy FFT coefficient. `gain` appends a final channel axis to the input shape. The Poisson implementation factors out powers of two. Heat and transport compose short steps and enforce contraction and unit phase magnitude respectively. The transport projection on an even grid retains only the real part at Nyquist.

## Plan a periodic P1 output

A 64-interval input can contain translated corners that are poorly represented on the same grid. The planner uses differences of adjacent slopes, a Fourier truncation estimate and a model-specific bound on the complex multiplier error. It returns an integer refinement factor and a conditional relative L² estimate. The estimate assumes exact arithmetic, a uniform periodic mesh and a valid gain bound for these exact weights.

```python
from pathlib import Path
import numpy as np
from examples.parameterized import checkpoint
from scientific_solvers import transport_resolution
from scientific_solvers.neural.propagation import transport_p1

model = checkpoint(Path("fit"), "transport")
initial = (-1.0) ** np.arange(65)
q, estimate = transport_resolution(
    initial,
    length=1.5,
    limit=0.05,
    gain_error=0.000057782547,
)
values = transport_p1(
    model, initial, length=1.5, speed=-1.0, times=[0.0, 0.125, 0.25], refinement=q
)
assert q == 8 and values.shape == (3, 513) and estimate <= 0.05
```

The repeated last node is required. A near-zero initial norm or an insufficient refinement budget raises an exception. Derive a new gain bound for any different checkpoint. For same-mesh prediction use `solve(problem, mesh, method="neural", operator=PeriodicP1(model), inputs=data)` on a uniform periodic advection line. This adapter does no refinement. The direct P1 function returns the refined array when requested. Neither call changes the workbench model library.

## Check a periodic trajectory before use

A small prediction error on smooth training data is not a guard against a faulty forecast. For a known band-limited periodic initial profile, `transport_bounds` takes its uniform cell averages and a proposed sequence of averages. It estimates the relative continuous L² error of each frame. The calculation uses a spatial projection bound and a separate, short-step Runge–Kutta polynomial with its remainder. It requires no model weights or future measurements.

`guard_transport` accepts a candidate only if every estimate meets the requested limit, including the initial frame when supplied. Otherwise it calls the provided recovery function once and checks that result too. Pass `None` if no proposal is available. A failed second check raises `ArithmeticError`. Handle malformed data, interruptions and timeouts explicitly.

```python
from examples.parameterized import QUERIES, checked_transport, finite_elements

p = QUERIES["transport"]
values, steps = finite_elements("transport", p)
verified = checked_transport(p, values)
assert not verified.recovered
biased = checked_transport(p, 0.75 * values)
assert biased.recovered
assert biased.bounds.max() <= 0.01
```

The example knows from the input definition whether at most two or three modes are present. It uses a 0.5% budget for the former and 1% for the latter. The recovery function solves by upwind discontinuous P1 with a fourth-order Taylor time integrator and reports P0 averages. With `--fit` the saved example also contains `transport_checked` and `transport_bounds`.

For your own arrays use the functions in `scientific_solvers` directly. Pass `max_mode` strictly below half the number of cells. Input data with detectable higher frequencies are rejected. Modes above the declared band that alias into low frequencies cannot be detected from samples. The estimate assumes a true band limit, a constant velocity, a uniform physical period, exact cell-average input and real arithmetic. It provides no guarantee for general initial data or floating-point execution.

## What was measured

![Maximum continuous relative L2 errors on the 12 matched development groups](reports/response.png)

Each cell contains two development draws of 64 physical problems each. Both the learned response and the partitioned hybrid passed every case under the proposed 5% ID and 10% shifted limits. The earlier neural control passed 1,233 of the same 1,536 problems. The hybrid accepted all 384 in-distribution proposals directly and corrected all 1,152 shifted queries. The largest error in 1,836 additional endpoint and combined-shift challenges was 0.8241% for the hybrid.

The comparison uses physical continuous relative L² error of the represented field. It includes spatial projection error between nodes or within cells. Transient scoring requires the initial frame and takes the largest error at times 1/16, 1/8 and 1/4. The diagram compares the previous standalone neural predictor, the new standalone predictor and the complete decomposed solver. The previous complete solver had already passed an earlier development study.

In a separate transport recovery experiment, 256 inputs each received six variants, including biased, unavailable and reversed predictions. All 1,536 resulting trajectories met the tighter budgets. None of the 256 unperturbed cases needed another DG solve. The largest measured post-initial error was 0.9824%. These trials reuse physical inputs across interventions.

In a full checkout `research/response/README.md` provides the full protocol, intervals, numerical controls, costs, bounds and reproduction steps. The partitioned experiment uses the original study solvers in a separate process. The portable example above exercises the current finite element library and standalone learned operators. The measurements cover low-mode Dirichlet rectangles and smooth periodic transport. They do not establish accuracy on all Basics or PDEBench inputs, discontinuities, general geometry, heterogeneous coefficients or a sealed client population.
