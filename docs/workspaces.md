# Four ways to work with the same PDE

[Start the local server](../README.md#start) and choose the task that matches your question. The tabs are independent entry points. A simulation can start directly in any of the three simulation tabs. Only fitting a **field** operator needs the optional PyTorch dependency.

| Question | Where to start | What to carry forward |
| --- | --- | --- |
| How does a discretization behave? | [Schemes](http://127.0.0.1:8765/#schemes) | A finite element configuration, convergence study or field |
| Can a learned map predict solutions for different inputs? | [Operators](http://127.0.0.1:8765/#operators) | A dataset, trial checkpoint, versioned model or prediction |
| How should components work together for this query? | [Orchestrators](http://127.0.0.1:8765/#orchestrators) | A strategy, the returned field and the reasons and costs of the decision |
| How do candidates compare on a fixed problem? | [Benchmarks](http://127.0.0.1:8765/#benchmarks) | Scores, fields, matched differences and a record of missing and failed runs |

## Language and search

The workbench displays one language at a time. Choose **EN** in the header for [English](reports/workspaces-en.png). The adjacent button selects [Simplified Chinese](reports/workspaces-zh.png). The setting applies to all four workspaces. Chinese is the default for new browsers and for the previous paired display. An existing English preference is preserved. The browser remembers the choice for this local address when storage is available. If storage is disabled, the setting lasts for the current page. Chinese needs a local font with the corresponding glyphs.

Equation search accepts either language, including a translated model name followed by a dimension such as **2D**. Press Enter to select a unique result after finishing text composition. In the operator library you can also filter by the Chinese equation name. Native menus display each choice in the selected language. A long filename can still require opening the menu.

Switching the display preserves the selected problem, form values, training progress, selected result and zoom. The action does not submit or stop a task. Comparison PNG images and case and convergence SVG figures use the active display. A field snapshot retains the original plotted values. User names, file paths, mathematical notation, plan keys, API replies and machine-readable downloads keep their original representations. Unrecognized external messages remain in the source language. Text and fonts require no external translation service.

## Reusing a result

```mermaid
flowchart LR
    S[Schemes] -->|Reference trajectories| O[Operators]
    S -->|Classical component| R[Orchestrators]
    O -->|Frozen weights| R
    R -.->|Request a fit| O
    S --> B[Benchmarks]
    O --> B
    R --> B
    C[Standard cases and evaluation protocol] --> B
    B --> E[Offline scores and observations]
```

## Run a first benchmark

1. Choose **Open** and select [benchmark-advection.json](../examples/benchmark-advection.json). The input specifies the PDEBench advection preset with speed 0.1. The two seeds generate two input fields. No HDF5 file or field weights are needed.
2. **Protocol** fixes the inputs, reference, metric, physical field and optional target. **Participants** selects second-order CG, second-order DG and regional NOEM. **Setup** gives all three the same coarse mesh and six observation times. You can select the neural elements here.
3. Choose **Run → Run benchmark**. Follow each participant. **Stop** stops the group and preserves fields already saved.
4. In **Scores**, compare the final field of each participant with the common first-order CG control. Switch **Case** to change input. **View fields** opens synchronized plots with a common time cursor, zoom, probes and signed differences. Changing the plotting baseline leaves the score unchanged.
5. Download **Scores CSV** for per-case measurements and **Download ZIP** for the setup, summary, scores and completed numerical fields. **Save figure** and **Save CSV** in the chart export the current view and its measurements.

To use a prepared field model, open [benchmark-routes.json](../examples/benchmark-routes.json). This study compares DG1, a field operator and two strategies that reuse them across six generated inputs on an unstructured mesh. It needs the default advection model at speed 0.1. The offline bundle includes it. A source checkout can instead select compatible weights under **Setup**. Compare **Routing across all cases** with the fields returned on each seed. The example limits of 1.0 for input RMS and 0.1 for relative disagreement are illustrative.

![Four participants compared across two generated inputs using the logarithmic scale](reports/workspaces-cases.png)

To measure actual discretization error, choose **Case → Analytic cases**, a model and a profile with a closed form. The analytic reference integrates the difference against the known solution. Use **Schemes** for a detailed mesh or degree study.

## Turn a scheme into data

1. In **Schemes**, choose **Applications → Advection**. Review the physical problem. In this example set the final time to 0.25. Choose **Discontinuous FEM**, degree 2, 16 intervals and five saved frames. Use one method on one problem.
2. In **Solver setup**, choose **Save to library** to keep the reusable configuration. **Generate data** copies the problem, selected scheme, step cap and supported observation grid into **Operators → Training setup**. The one-off solve in Schemes is optional.
3. Choose **Generated · Scheme** to solve each new input on demand. To keep the same trajectories for several fits, set the pair counts and choose **Generate dataset**. Enter an unused name and the number of extra development examples per distribution. **Generate and use** stores complete trajectories and selects that dataset for training.
4. In **Operators**, train, check development metrics and refine as needed. See the [operator guide](operators.md) for model composition, validation, independent tests and cleanup. To start from the same DG example directly, open [scheme-data.json](../examples/scheme-data.json) in Operators.

![Operators training setup after selecting a DG method](reports/workspaces-operators.png)

The [Basics and application equations](finite-elements.md#equation-libraries) share finite element settings. Basics provides controlled verification problems. The 11 application families have variable inputs suitable for field-operator experiments. A successful paired Basics calculation offers **Apply to PDEBench**. **Use in Applications** transfers a paired method and generated mesh for setting up a new variable-input problem. You can also select a compatible saved scheme under **Generated · Scheme**.

The operator grid uses an equal interval count in each dimension. It supports structured and unstructured generation, up to 2,048, 64 or 12 intervals per axis in 1D, 2D or 3D respectively, with at most 65 frames and a separate size limit. A custom mesh or unequal counts require a new training grid. Review the message and selected values on transfer. For a discontinuous solution, the training observation at a shared vertex averages its incident traces with cell-volume weights. Transient frame zero contains the supplied input state. The native solution in Schemes retains its traces and coefficients.

## Compose and inspect a strategy

Select **Use in Orchestrators** on a single application scheme, open a model in Operators and reuse it, or start on **Strategy**. Choose **Problem** to specify a query, then **Components** to connect the pieces. At **Mesh**, set the spatial grid and observation times. **Run → Run strategy** leads to **Decision**.

| Strategy | Work performed | Output |
| --- | --- | --- |
| Input gate | Compute the mesh-weighted RMS of the standardized input features, including the geometry and physical channels used by this model. | At or below the limit, run the field operator. Above it, run the classical component. Only the selected component solves. |
| Agreement gate | Predict and solve the same query. Compute the space-time L² difference relative to the scheme on the common timeline. Select a component or use the largest relative gap. | Use the prediction at or below the limit. Return the classical field if the limit is exceeded or a selected reference norm is at most 10⁻¹². |
| Regional NOEM | Fit the local element response, use it inside the painted cells and assemble the continuous host problem. | Reconstruct the field on the enriched topology. Inspect the region, retained degrees of freedom and interior residual. |

![Orchestrators connects the pinned field model to a second-order DG scheme](reports/workspaces-components.png)

The first two strategies use a field operator with matching physics and horizon. Choose from the model list, or use **Train in Operators** to open a training plan with the current scheme as a reference. With matching physics, returning the checkpoint to the originating tab restores the other components, mesh and rule. A direct handoff from a trial with a recorded numerical teacher preselects that scheme in the new strategy. **Open model** lets you inspect an explicitly pinned version. To change an automatic choice, select a compatible version. On a parameter sweep, each problem needs its own match.

The default response to numerical prediction failure is **Stop and report**. **Return scheme** explicitly permits the classical calculation on a numerical prediction failure. A missing, incompatible or changed model requires correction before running. Regional NOEM uses its distinct [element operator](architecture/overview.md#neural-operator-elements) and takes a cell selection. It has no dependency on a global field checkpoint.

These settings are user-defined routing rules. Estimate useful limits on independent development or calibration data. A small input score or small disagreement cannot establish accuracy. No benchmark labels enter the rule. Inspect the reason, score, controlling field when applicable, model identity, returned method and separate costs on **Decision**.

## Compare, export and reopen

- **Case** groups the 375 PDEBench presets by equation. For large groups, search by filename and press Enter on a unique match. A preset sets physics. **Protocol → Use local HDF5 inputs** loads a specific sample when the matching file is available. The score header distinguishes generated, file-backed and modified cases.
- **Protocol** permits a single input, a physical parameter sweep or 2–24 distinct generated seeds or file indices. Deterministic profiles can produce the same field for different seeds. Refinement and degree studies have their own case axes. The preview shows the first realization.
- **Participants** accepts one to four methods. Choose **Compare methods** for a group. **+ Add order** compares degrees, **+ Add version** compares field checkpoints, and **+ Add variant** compares two settings of a gate. Configure distinct versions or routing rules under **Setup**. **Add from library** retains the target physics, mesh and scoring settings. A regional NOEM recipe needs the same mesh. A pinned strategy needs compatible physics.
- A case shares the input, output times and coarse mesh. Each method retains its own numerical representation. The server performs any scoring after the participants finish that case. The shared CG control runs once per case with degree 1 and the same time-step cap. Its time is separate from participant cost. The agreement gate's own classical solve is part of its cost.
- **Scores** reports final spatial L² or relative L² per field. Select one field, or use the largest value over all fields. A reference norm at most 10⁻¹² leaves the relative measure unavailable. If a required value is missing, the aggregate stays unscored. With **No reference**, measurements of error are omitted. Execution success, agreement and meeting a target have distinct meanings.
- **Compare cases** plots each input separately. Choose **Score** or **Solve time**, toggle **Log scale** for positive values that span orders of magnitude, and select a group to open its fields. A dot marks zero, a cross marks a missing value and the dashed line shows a target inside the plotted range. **Save SVG** exports all groups. Concurrent solve times include contention. Avoid treating them as isolated timings.
- **All cases** gives completed, failed and scored counts, the arithmetic mean and maximum over scored cases and the number within target. For incomplete groups, **Matched cases** gives a second summary restricted to the cases with a score for every participant. The `matched` column in Scores CSV marks those cases. Equal coverage counts alone can describe different inputs. Routing counts cover completed selections only. An unavailable sample remains selectable. A failed participant does not erase its siblings. The CSV includes rows for missing outcomes and repeats shared costs once per row. Count shared control time once per case and participant time once per case and method.
- The generated BlastWave profile needs at least one vertex inside its small central ball. A three-interval grid misses this region. For a support check, try four structured intervals per axis. Resolving the shock accurately requires a separate convergence study.

### Measure a file observation

With local file inputs, expand **Compare with a PDEBench file** after solving. Choose a stored frame or leave the index blank for the last one. **Compare participants** verifies the original input and reads one snapshot for all completed participants in the current case. **Compare all cases** repeats this on the batch in order. **Stop reading** cancels further requests. The optional observations leave the saved run, decisions and scores unchanged.

The batch table reports the number of cases with measurements for every participant. Only that intersection contributes to each field's arithmetic mean and maximum of the per-case file RMSE. **Measurements by case** and the downloads retain unavailable and failed entries. The file and mesh columns use different spatial conventions. See [file comparison conventions](pdebench.md#compare-a-saved-prediction) for archive-grid RMSE and solver-grid L². JSON contains the zero-based case indices, time alignment, error messages and summary. CSV uses one-based case numbers, original sample indices, availability, inclusion flags, per-field measurements and input and weight fingerprints. Store both files separately from the run ZIP.

## Keep and reopen work

Use **Save setup** or **Save plan** to keep portable inputs. On a fixed problem the completed setup records the resolved weight fingerprints. Use **Runs** to reopen simulation results while the process retains them. In Operators the same button opens persistent experiment history. The method library stores named, immutable setups in the configured model directory. Removing a recipe leaves datasets, training records and weights in place.

Existing `study/1` files still open. A setup with explicit `workspace` selects its own tab. For older files, numerical-only problems open in Schemes, compositions in Orchestrators and presets, mixed comparisons and individual global predictions in Benchmarks. Historical reports retain their original measurements. Rerun with a protocol to produce new scores. A saved field JSON opens read-only.

For code and protocol details see the [Python example](../examples/workspaces.py), [command registry](COMMANDS.md#four-workspaces), [architecture](architecture/overview.md) and [verification record](reports/workspaces.md).
