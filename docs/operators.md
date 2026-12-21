# Operator training, inference and evaluation

For constant-coefficient Poisson, heat and signed transport, the [spectral response guide](response.md) shows how to fit and reload a frequency-dependent model, propagate a field and plan a periodic P1 output mesh. These Python operators and their demonstration weights are separate from the workbench trial library.

For periodic advection at fixed speed, open the [64-interval linear Fourier plan](../examples/operator-advection-fine.json).
It uses 80 epochs and data seed 812. Run development validation on 32 inputs per
distribution with an amplitude multiplier of 1.6. The earlier study in `research/accuracy/README.md` in a full checkout
also checks the translated field between vertices. The workspace metric alone
does not include that interpolation error.

[Open Operators](http://127.0.0.1:8765/#operators) on the same local server as the [other workspaces](workspaces.md). To start a server from a checkout in the existing Python 3.14 environment, run

```sh
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m scientific_solvers serve
```

You can work in three ways.

| Starting point | First action | Result |
| --- | --- | --- |
| A new model | Choose an equation family and arrange the blocks | A trainable plan |
| A trained model | Open **Model library** or use **Import weights** with a Scientific Solvers NPZ | Direct inference, validation or a fine-tuning trial |
| An earlier run | Choose **Runs** in Operators, search by name or ID, then reopen a run | Its settings, curves, results and available recovery actions |

Use **Open** to read a plan and **Save plan** to export normalized JSON. A plan for a fitted model identifies local weights by fingerprint. Copy the weights separately when transferring machines. Active jobs survive a browser reload. The local server has one compute slot shared with simulations. Keep a single server for each models directory.

## First experiment

1. Choose **Open** and [operator-advection.json](../examples/operator-advection.json). This uses periodic advection on the unit interval up to time 0.5. It fits a mixed network on 32 independent trajectories and selects weights on eight other trajectories. No dataset download is needed.
2. Open **Architecture** to inspect the input channels, three blocks and five predicted times. Try changing the middle Graph block to Fourier and watch the parameter count change. Reopen the file to reproduce the original settings.
3. Choose **Training setup**, **Review training** and **Start training**. A CPU fit uses 60 epochs of four AdamW updates, subject to early stopping. PyTorch is required for fitting. Use **Check device** to inspect the available CPU or CUDA environment.
4. After training choose **Evaluate model**. Keep **ID + OOD**, set **Samples per distribution** to 8 and the OOD multiplier to 1.6. Keep the training grid, frame count and dataset seed. To reproduce the example limits, enable **Set error limits** for field `u` and **Relative L²**, then enter 0.10 for ID and 0.18 for OOD. Choose **Run validation**.
5. Select a sample and inspect the prediction and signed error. Choose **Fine-tune weights** to change the optimizer settings for a new trial. For a repeatable comparison, keep the same development inputs and reference source. To save an independent assessment, proceed to **Finalize** only after choosing the candidate and its protocol.

The [development measurements](reports/operators.md) include this example, a separate four-architecture comparison and numerical limits. The example thresholds illustrate the interface. Select limits appropriate to the physical application before testing.

## Architecture

![A Fourier, graph and Fourier stack with its channel dimensions and parameter count](reports/operators-structure.png)

Choose among the 11 [PDEBench families](pdebench.md). The model signature fixes the equation, coefficients, profile, domain, boundary and observation horizon. A different realization, mesh or field sample can use the same weights. **Basics** remains the controlled algorithm verification collection. The NOEM local element solver has its own training contract.

The **Fourier**, **Graph**, **Branch × trunk** and **Mixed** templates are editable. Insert, duplicate, reorder and remove blocks. The input lift and output projection adapt to the equation. All internal blocks have the selected common hidden width. Use at least one spatial mixer and at most 12 blocks. The UI accepts data-only configurations.

| Block | Spatial operation | Controls |
| --- | --- | --- |
| Fourier | Project onto mesh-weighted harmonics, mix channels per frequency and synthesize at vertices | Frequency radius shared by spectral blocks |
| Graph | Pool incident simplex-edge features and directional moments on the mesh, identifying periodic traces | Mesh connectivity and hidden width |
| Branch × trunk | Learn coefficients from global moments and multiply them by a learned basis evaluated at nodes | Branch rank and frequency radius |
| Pointwise | Update channels at the same vertex | Hidden width |

Each block also has an affine local map, a choice of SiLU, GELU, Tanh, ReLU or linear activation, and a skip weight between zero and one. All output times are predicted together. For a transient problem, the input supplies the first frame. Requesting a denser observation grid interpolates the learned time readout. See the [operator mathematics](architecture/overview.md#neural-operators).

## Training setup

Use **Experiment** to name a trial. In **Physics**, choose a preset or edit its coefficients, domain, profile, boundary and horizon. Available supervised archives constrain the physics. A fixed model can only be tuned with compatible physics and its trained number of frames. **Detach** starts fresh weights. Architecture edits require fresh weights.

| Setting | Behavior |
| --- | --- |
| Supervision | Choose a source below. The validation partition is separate from the optimization pairs. |
| Mesh | Set intervals per axis, structured or unstructured connectivity and an optional mesh seed. A local dataset fixes its mesh and times. |
| Time | Choose saved frames for transient data. The maximum time step applies to generated numerical references. The numerical solver can shorten steps. |
| Seeds | The dataset seed selects inputs or shuffles within fixed roles. The training seed controls initial weights and epoch permutations. |
| Objective | MSE, MAE, Huber or relative L² on normalized training outputs. Spatial weights use lumped quadrature. Only training data determine new normalization statistics. |
| Optimizer | AdamW, Adam or SGD with momentum 0.9. Set the learning rate, weight decay and positive gradient norm clip. |
| Schedule | Constant, cosine down to 5% of the initial rate, or stepped at 50% and 75% of the epoch range. |
| Training mode | Fit new weights, tune all weights or update the readout only. Fine-tuning retains the original normalization. |
| Patience | Stop after the specified number of completed epochs without a strictly smaller validation loss. Zero disables early stopping. |
| Device | Explicit CPU or CUDA. A missing CUDA device or PyTorch installation is reported before optimization. Portable inference uses CPU NumPy and SciPy. |

The preview calculates shapes, trainable parameters, optimizer updates, generated vertices and cells, and estimates working arrays. Allow additional memory for the framework, reference solver, sparse operations and storage. The local worker bounds individual jobs, including 4 million parameters, 100,000 updates and an estimated 1.5 GB of arrays. Other joint limits apply. Reduce batch size, mesh resolution, frames, sample counts, frequency radius or width when a plan is rejected.

## Data sources

Each sample is a complete trajectory or a steady field. Never divide one trajectory by frame between fitting and assessment. Choose data that you are authorized to use.

| Source | Training and ID references | OOD references |
| --- | --- | --- |
| **Exact · Periodic translation** | Periodic 1D advection with the piecewise-linear input evaluated at the translated foot of each characteristic | Apply the same translation to a shifted input |
| **Generated · Scheme** | Independent inputs and a configured finite element scheme. Reuse a saved scheme or specify its formulation and order. | Solve the same PDE again for the shifted inputs |
| **Generated datasets** | Reuse the training and validation partitions stored alongside the local model library. | Read the generated development partition when available. |
| **PDEBench · training file** | Interpolate stored fields from a designated training archive onto the query mesh and uniform observation times | Transform distinct initial samples and compute new continuous FEM references |
| **Local dataset** | Read only the requested partition of an explicitly declared dataset | Use the supplied OOD partition and its shift description |

For generated or archive inputs, an OOD multiplier from 1.05 to 4 scales pressure for compressible flow, initial water depth for shallow water and permeability for Darcy. It divides the initial population for scalar reaction–diffusion and multiplies the initial state for the remaining families. PDE coefficients stay fixed. This tests one type of covariate shift. It provides no guarantee that the two populations have disjoint supports or that the model transfers to different PDE coefficients.

### Generating data with a scheme

On **Training setup**, select **Generated · Scheme**. Training can call this solver on demand or use a persistent dataset. For the latter, choose **Generate dataset**, provide a new name and optionally request a number of extra examples for each of development ID and OOD. The generation job can be stopped. It publishes a complete dataset only after writing its trajectories and metadata. **Runs** lists the generation report and ZIP. Each saved dataset has a digest covering its manifest and partition identities. The teacher settings, mesh, input seed and time grid are recorded. A changed dataset cannot silently replace a pinned training source.

The [scheme handoff](workspaces.md#turn-a-scheme-into-data) describes the training grid and averaging of DG traces. The generated dataset lives under `.operators/datasets/operator-data` in the model directory. External `--data-dir` inputs stay separate. Generated libraries contain no final partition. **Finalize** can use the recorded teacher to generate fresh independent examples. Older plans with `source: "cg"` retain the original continuous FEM source.

### PDEBench training files

Start with `--data-dir /path/to/data` and the optional HDF5 reader. The pinned catalogue distinguishes 57 training files, 41 test files and 277 files without a declared split. Only available, compatible batched files explicitly marked as training can supply supervised labels. An input-only query reads initial data, forcing or permeability. An [offline simulation observation](pdebench.md) is a separate action.

The original trajectory index, modulo ten, fixes the role before any shuffle. Indices 0–4 train, 5 selects checkpoints, 6 and 7 evaluate ID and OOD during development, and 8 and 9 are reserved for the final test. Use a common time axis starting at zero and covering the requested horizon. The plan records the selected indices and an archive identity derived from filename, size, modification time, dimensions and time axis. Preserve the original files. This metadata check cannot detect every possible change to field contents.

### Local trajectories

Here is a complete small dataset writer. Run it once from the checkout with `PYTHONPATH=src` and a fresh dataset name.

```python
from pathlib import Path

from scientific_solvers import Problem
from scientific_solvers.lab import Grid, Source, write_dataset

root = Path(".local/my-data")
p = Problem("advection", end=0.25)
grid = Grid(16, 6, kind="unstructured", grid_seed=91)
mesh = grid.build(p)
source = Source(grid, "translation", seed=911)
sizes = {"train": 24, "validation": 6, "id": 6, "ood": 6, "final_id": 6, "final_ood": 6}
parts = {}
for role, n in sizes.items():
    seal = "reserved" if role.startswith("final_") else ""
    parts[role] = list(source.pairs(p, mesh, role, n, seal=seal))
write_dataset(
    root, "waves", p, grid, parts, shift="Initial amplitude multiplied by 1.6"
)
```

Start `python -B -m scientific_solvers serve --data-dir .local/my-data`. Select **Local dataset** and **waves**. The writer creates `operator-data/waves/manifest.json` and individual numeric NPZ files. It refuses overwrites, duplicate input fields, invalid initial frames and missing shift descriptions. Selected inputs and trajectories are checked against their hashes. Unused partitions can be omitted. If only one development distribution is available, the workspace selects it. A final assessment using this source requires both final partitions. Choose a different reference source explicitly if these partitions are absent.

To use your own data, replace each pair with `(Inputs(...), values)`. Use finite real arrays in the mesh's vertex and cell order. The target shape is `[frames, vertices, fields]` at uniform times from zero to the horizon, or one steady frame. Transient inputs use `state[vertex, component]`. Incompressible flow also needs `force[vertex, 2]` and omits pressure from the input state. Darcy takes `permeability[cell]`. Keep full physical units. The training code applies the [field transforms](architecture/overview.md#neural-operators).

## Training and recovery

**Train** shows preparation progress, epoch and batch, elapsed time, loss, learning rate and peak pre-clipping gradient norm. Hover or use the slider to read a curve. Epoch 0 measures the starting weights. If training never improves on them, the best checkpoint remains epoch 0. The latest checkpoint always denotes the last completed epoch.

- **Pause** keeps the run and its optimizer state. **Stop** cancels the active worker. Both can resume if their recovery files remain. A partial epoch is rerun from the last complete checkpoint.
- **Resume training** uses the original inputs, settings, optimizer moments, learning-rate schedule and epoch permutation. Use the same runtime and device for reproducibility. GPU kernels and different libraries can affect rounding.
- **Edit settings** starts a new trial with the previous setup. **Fine-tune weights** starts a new optimizer from the selected parameters. It reduces the suggested learning rate by a factor of four. You may change it. The parent trial and its files remain intact.
- A dashed parent curve is available for matching validation inputs, target fields, grid and objective. Use the physical development diagnostics when comparing different normalizations or objectives.

For a job interrupted by a server or CLI exit, return to **Runs**, select the record and resume it. On POSIX the server and CLI can detect an absent worker process. Keep the dataset and models directory available. File corruption or an incompatible data manifest is reported. Restore the original file before resuming.

## Inference and assessment

### Predict without a reference

Open a fitted model and select **Inference only**. Choose the equation input, a generated or shifted sample, a local PDEBench input or **Input arrays · JSON**. For JSON, set the mesh first. Download **Input template** and **Mesh JSON**, edit only the array values in the template and use **Read JSON**. Mesh indices start at zero. Solve with **Run inference**. The result includes timing, ranges, final integrals and the predicted field. No target trajectory is needed.

Use the slider or play control to animate, switch components, inspect a slice in 3D and zoom by wheel, pinch or selection. Move over the plot for a probe and click to pin. **Vertex values** reports the actual coordinates and numerical values. Download each prediction as a Solution NPZ or field CSV.

### Check and improve a model

**Validation** uses development partitions separate from training and checkpoint selection. ID samples follow the training distribution. OOD samples use the described shift. Choose either or both. The summary pools the requested samples and predicted times per component. Expand **Per-sample diagnostics** and use **Error over time** for detail. Transient metrics exclude the supplied initial frame.

![Development results with distinct ID and OOD limits](reports/operators-validation.png)

| Diagnostic | Meaning |
| --- | --- |
| Relative L² | Square root of summed integrated squared error divided by summed integrated squared reference. Undefined at zero reference energy. |
| RMSE | Root mean integrated squared error per unit domain measure |
| MAE | Mean absolute nodal error with lumped spatial weights |
| Max absolute error | Largest absolute nodal discrepancy |
| Mean bias | Signed domain average of prediction minus reference |
| Integral error | Mean absolute difference between spatial integrals |
| Gradient RMSE | Root mean square of the spatial gradient error, weighted by cell measure |

The squared field norms use the exact mass matrix of the piecewise-linear interpolants on this mesh. All predicted frames have equal weight. The gradient is constant within each simplex. A measured discrepancy includes reference and sampling error. This evaluation uses physical fields. Training loss uses transformed normalized coordinates.

Select **Set error limits** to evaluate a chosen metric and field against explicit maxima. The comparison uses absolute magnitude for mean bias. A missing relative error stays undefined. You may leave one limit blank when comparing both sets. Limits are descriptive and never select a checkpoint or change the weights.

**Compare on identical trajectories** offers earlier development runs whose physics, mesh, sample order, inputs, reference fields and observation times match. The table subtracts the baseline from the current result for shared metrics. The time plot overlays both runs for a shared quantity. Final tests stay out of this comparison.

![A shifted advection input with the prediction, reference and signed error at time 0.5](reports/operators-fields.png)

If a field is unsatisfactory, inspect where the error occurs. A rising validation loss with falling training loss warrants checking overfitting. A large shift penalty warrants reviewing the range of training inputs. Use **Fine-tune weights** for the next trial. During the same browser session the new trial reuses the last successful development configuration for comparison. For a different architecture choose **Train from scratch** or **New**. Save a plan to repeat these settings in another session.

## Finalization and cleanup

1. Choose the **Best validation** or **Latest** weights. **Finalize** lets you name the model, set the independent ID/OOD reference source, specify samples, select diagnostics and review limits. Confirm that this test source is independent of any prior fitting, especially for imported models.
2. **Lock, test & save** snapshots the exact weights, reserves the protocol and opens the test partitions. The model fingerprint can be finalized once in this models directory. Generated tests use a dedicated stream keyed by the frozen run. Local tests reserve the selected inputs and partition identities. The workspace keeps hashes of observed input arrays across experiments, including cleaned trials. A local final plan that reuses an exact training or development input is rejected before locking. A copy on a different mesh or outside this models directory may not be detected. A designated PDEBench archive has one final pool per filename. A failed or stopped final test can only retry its locked request. It retains its recovery files.
3. A completed test records the measured outcome even if a limit was exceeded. The saved model card includes the protocol and diagnostics. An operational success or a verified file is not an accuracy guarantee. Keep final labels and scores outside optimization, model selection and runtime decisions.
4. Download **Model NPZ**, **Model card** and **Experiment ZIP**. A training ZIP contains configuration, history, a learning CSV and available checkpoints. A development ZIP includes the retained predictions and references. The final ZIP includes frozen weights and the final report, plus the originating training plan and curve when recorded. Raw final labels are never exported.
5. Use **Review cleanup** or **Runs → Clean up** to preview the number of files and bytes, then confirm for that run. Cleaning a trial removes checkpoint and optimizer recovery. Cleaning predictions removes retained fields. Historical records, reported metrics, saved versions and source data remain. For a custom array query, the saved plan still includes the input numbers. Retain any needed model or fields before cleanup.

**Use in Orchestrators** and **Evaluate in Benchmarks** pin the exact model fingerprint. A trial checkpoint is copied into the numeric library on first reuse. The trial remains available for development and no independent tests run. A saved, imported or default version is reused directly. Reopening a matching strategy or participant from Operators restores the originating setup. Direct handoffs use the model physics and selected grid. File inputs can transfer to Benchmarks. Custom array and shifted queries stay in Operators and can be exported as fields. Pinning one version across a physical parameter sweep is unsupported.

The default models path is `.local/scientific-solvers/models`. The `.operators` subdirectory stores `runs`, `library`, `imports`, `datasets` and `locks`. The host filesystem needs local hard-link support. Use `--models` to choose another location. Keep these records private. Plans for input arrays contain the query itself. Exported files can include measurements from your local datasets. Model NPZ files use numeric arrays and metadata. A separate training record is required to establish the origin of the weights. Importing an NPZ alone cannot establish that independent data were withheld.

## Python walkthrough

The web and CLI interfaces share the same plan parser. This example runs the supplied configuration and both kinds of development checks in a temporary directory. It uses no final samples.

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from scientific_solvers.lab import preview, run

plan = json.loads(Path("examples/operator-advection.json").read_text())
with TemporaryDirectory() as temp:
    models = Path(temp)
    print(preview(plan, models=models)["summary"])
    trial = run(plan, models=models)
    assert trial["status"] == "success", trial.get("error")
    target = {
        "trial": trial["id"],
        "checkpoint": "best",
        "fingerprint": trial["fingerprint"],
    }
    check = {
        "operation": "validate",
        "target": target,
        "data": plan["data"],
        "distribution": "both",
        "samples": 8,
        "shift": 1.6,
        "metrics": ["relative_l2", "rmse"],
        "criterion": {
            "field": "u",
            "metric": "relative_l2",
            "limits": {"id": 0.10, "ood": 0.18},
        },
    }
    report = run(check, models=models)
    assert report["status"] == "success", report.get("error")
    print(report["report"]["criterion"])
    forecast = run({"operation": "infer", "target": target}, models=models)
    assert forecast["status"] == "success", forecast.get("error")
    print(forecast["report"]["fields"])
```

For custom loops, `Architecture`, `Block`, `Training` and `fit_epochs` provide the same differentiable operators without the job store. Each yielded `Checkpoint` contains the baseline or completed epoch, portable model, optimizer state, metrics and best epoch. Reuse `resume=checkpoint` with identical examples and options. Pass `initial=checkpoint.model` for a fresh optimizer.

Load a saved model with `FieldNetwork.load(path, expected=fingerprint)`. For repeated queries on the same mesh, pass `model.on_mesh(mesh)` as the `operator` argument to `solve(..., method="neural")`. This reuses geometry while keeping each query independent. Use `scientific_solvers.lab.import_model(path, models=directory, expected=fingerprint)` to add a trusted model to a different library. See the [command registry](COMMANDS.md#operator-experiments) for noninteractive runs.
