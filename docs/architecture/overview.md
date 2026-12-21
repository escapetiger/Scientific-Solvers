# Toolbox architecture

One Python distribution serves the [Basics models](../finite-elements.md#equation-libraries) and [PDEBench applications](../pdebench.md). Both use the same [method catalogue](../finite-elements.md#method-selection), FEM library, study engine and result representations. The [four workspaces](../workspaces.md) share method definitions, the local model library and simulation input contracts. ADR-0010 records the current boundaries in a full checkout. The [verification record](../reports/basics.md) separates empirical rates, solver comparisons and independent observations.

## Flow of a simulation

```mermaid
flowchart TD
  A["Python, CLI or local workbench"] --> B["Study or single solve"]
  B --> C["Equation, physical parameters and mesh"]
  C --> C1["Basics analytic profile"]
  C --> C2["PDEBench generated or HDF5 input"]
  B --> D["Method, formulation and degree"]
  C1 --> E["Forward solve"]
  C2 --> E
  D --> E
  E --> F["CG, DG and specialized weak forms"]
  E --> G["Frozen neural operator"]
  E --> H["Continuous FEM with NOEM reduction"]
  D --> R["Optional query-time routing"]
  R --> F
  R --> G
  F --> I["Solution"]
  G --> I
  H --> I
  I --> J["Observations and exports"]
  I --> K["Offline comparison and convergence"]
  L["Closed form, CG control or measured data"] --> K
```

| Responsibility | Code | Boundary |
| --- | --- | --- |
| Value and storage checks | [_checks](../../src/scientific_solvers/_checks.py), [_codec](../../src/scientific_solvers/_codec.py) | Validate scalar controls, preserve finite values and write data-only metadata |
| Mathematical inputs | [catalog](../../src/scientific_solvers/catalog.py), [basics](../../src/scientific_solvers/basics.py), [problems](../../src/scientific_solvers/problems.py), [mesh](../../src/scientific_solvers/mesh.py), [inputs](../../src/scientific_solvers/inputs.py) | No backend, observation or model selection inside the physical problem |
| Persistence | [pdebench](../../src/scientific_solvers/pdebench.py), [solution](../../src/scientific_solvers/solution.py) | Separate initial data, coefficients and recorded observations |
| Finite element library | [fem](../../src/scientific_solvers/fem/), [discretizations](../../src/scientific_solvers/discretizations.py), [finite_elements](../../src/scientific_solvers/finite_elements.py), [representation](../../src/scientific_solvers/representation.py) | Compose standalone mathematical objects, check method availability and preserve coefficient histories independently of plotting |
| Nonlinear balances | [Bernstein products](../../src/scientific_solvers/numerical/bernstein.py), [viscosity](../../src/scientific_solvers/numerical/viscosity.py), [space](../../src/scientific_solvers/numerical/space.py), [laws](../../src/scientific_solvers/numerical/laws.py), [evolve](../../src/scientific_solvers/numerical/evolve.py), [projection](../../src/scientific_solvers/numerical/projection.py) | Test and trial functions, weak forms, boundary contributions and stable time increments |
| Trained operators | [field](../../src/scientific_solvers/neural/field.py), [simplex](../../src/scientific_solvers/neural/simplex.py), [condensation](../../src/scientific_solvers/numerical/condensation.py) | Independent frozen field and local response operators |
| [Parameterized problems](../response.md) | [Spectral gains](../../src/scientific_solvers/neural/response.py) and [field propagation](../../src/scientific_solvers/neural/propagation.py) | A learned multiplier on a bounded frequency interval and an explicit spatial representation. The [periodic estimator](../../src/scientific_solvers/estimates.py) supplies query evidence. Orchestration chooses resolution and checks recovery. |
| Trainable field operators | [architecture](../../src/scientific_solvers/neural/architecture.py), [epochs](../../src/scientific_solvers/neural/epochs.py), [tensors](../../src/scientific_solvers/neural/tensors.py) | Pure shape and geometry contracts with optional differentiable kernels loaded by fitting |
| Experiments | [plans](../../src/scientific_solvers/lab/plans.py), [data](../../src/scientific_solvers/lab/data.py), [experiments](../../src/scientific_solvers/lab/experiments.py), [worker](../../src/scientific_solvers/lab/worker.py), [metrics](../../src/scientific_solvers/lab/metrics.py) | Separate trajectory roles before training. Snapshot parents, evaluate development or independent partitions and persist versioned weights |
| Classical components | [schemes](../../src/scientific_solvers/schemes.py) | Shared options and limits. Explicitly reduce native fields to supervision values only at the dataset boundary |
| Strategy | [orchestrators](../../src/scientific_solvers/orchestrators.py) | Bind one compatible model and scheme. Choose a returned solution without consulting any observation labels |
| Benchmark | [benchmarks](../../src/scientific_solvers/benchmarks.py), [scores](../../src/scientific_solvers/studies/scores.py) | Classify cases and measure native fields. Preserve score availability and cost independently from execution success |
| Method library | [library](../../src/scientific_solvers/studies/library.py) | Verify content-addressed recipes and revalidate every application to a new case |
| Execution and evidence | [solve](../../src/scientific_solvers/solve.py), [training](../../src/scientific_solvers/training.py), [comparison](../../src/scientific_solvers/comparison.py) | Training and offline controls call the forward path. The forward path has no training or reference dependency |
| Studies | [catalogue](../../src/scientific_solvers/studies/catalogue.py), [specification](../../src/scientific_solvers/studies/specification.py), [jobs](../../src/scientific_solvers/studies/jobs.py), [worker](../../src/scientific_solvers/studies/worker.py) | Validate options and resource budgets, schedule cases, collect observations and publish completed local files |
| Applications | [CLI](../../src/scientific_solvers/__main__.py), [workbench](../../src/scientific_solvers/workbench/) | Resolve user choices, model and data locations, process lifetime, reports and downloads |

## Fields and meshes

`Problem` binds equation family, domain, boundary, physical coefficients, horizon, input profile and realization seed. `Inputs` carries the sampled benchmark fields, optional nodal forcing and Darcy cell coefficients. Basics profiles are evaluated directly at physical coordinates. The initial or forcing profile belongs to the query. The exact later solution is available only to observation code. `Mesh` owns a detached, read-only float64 coordinate array and int64 connectivity. `Solution` returns physical values of shape `[frame, node, component]`, immutable observation times and diagnostics. In DG the flat node index is `cell * (dimension + 1) + local_vertex`. Use `local` to inspect cell traces and `at(..., cell=...)` to select a discontinuous side. VTU output duplicates DG vertices to preserve jumps.

Structured boxes are split by axis permutations into conforming simplices. Unstructured lines have nonuniform spacing. Unstructured rectangles use perturbed interior vertices and a Delaunay triangulation. Unstructured three-dimensional grids perturb interior nodes and subdivide a random subset of tetrahedra. Opposite periodic faces share the same tangential coordinates. Mesh construction checks connectivity, nonzero volume, total volume, incidence, interior alignment and exterior face locations. External files must provide a conforming linear simplex tiling of an axis-aligned box. File imports use the leading physical coordinates. The workbench accepts a JSON object with `points` and `cells`. A saved setup records the selected topology and NOEM cell indices.

### Archive transfer

The [sampling routines](../../src/scientific_solvers/sampling.py) transfer between a tensor product of physical file coordinates and the actual simplices. Nodal interpolation is the default for transient inputs. It can miss small-scale features or turn an underresolved oscillation into a low-frequency component. When the file is finer than the solver mesh, an optional lumped P1 projection uses all initial samples in a vertex support.

Let $x_k$ be a stored point and $v_k$ its dual box volume. On each axis take the midpoints between consecutive file coordinates, closed by the physical endpoints. Form the tensor product of those lengths. Let $N_i$ be a continuous nodal test function after identifying periodic vertices. With conserved initial values $q_k$, project by

```math
m_i^h=\sum_k v_k N_i(x_k),\qquad
q_i^h=\frac{\sum_k v_k N_i(x_k)q_k}{m_i^h}.
```

An interface sample contributes once. The test trace is continuous, so one incident cell suffices. Clip tiny negative barycentric values within the location tolerance and renormalize them to partition unity. Missing support at any retained vertex raises an error. Each projected value is a convex combination. The source quadrature integral equals $\sum_i m_i^h q_i^h$. The discrete masses $m_i^h$ can differ from exact P1 element integrals on a general mesh. This identity alone does not guarantee exact conservation in a later solve.

Use density, momentum and total energy for gas, depth and momentum for water, and component values for other inputs. Return primitive variables after projection. Force components use the same test functions as velocity. DG starts with copies at its local vertices. NOEM prolongs the coarse input as usual. Darcy uses cell permeability sampled at the simplex centers. The projection applies only to initial data and forcing. The [input check](../pdebench.md#transferring-fine-initial-data) samples this representation back onto the full physical file grid. Each input channel has its own RMSE, input RMS and ratio. The same operation compares saved predictions to an observation only when separately requested.

## Native finite element library

`fem` depends on array checks, mesh geometry and sampling primitives. Its operators never start an application, choose a model, open a reference file or change the execution environment. `Space` and `TensorSpace` tabulate physical values and derivatives on simplices and Cartesian boxes, respectively. `TraceSpace` uses aligned face coordinates. `NURBSPatch` supplies its own knot spans and physical map. Coefficients and solution histories are detached, read-only CPU arrays in binary64. Local and global indices use signed 64-bit integers.

Test indices precede trial indices. Local dense blocks retain DOF maps for assembly, action and elimination. `PartialForm` stores weighted quadrature data and applies the basis and its transpose around each pointwise map. Scalar tensor interpolation and gradients use successive one-dimensional contractions. Integration on material subcells uses physical tabulation on each side. The [library guide](../finite-elements.md) describes the supported operators and boundary conventions.

`catalog` groups the model definitions in `BASIC_EQUATIONS` and `PDEBENCH_EQUATIONS`. `ALL_EQUATIONS` is their union. The earlier names `FEM_EQUATIONS` and `EQUATIONS` remain import aliases. `discretizations` resolves one method family to supported formulations and validates only the controls used by that choice. Its method identifiers carry no fixed degree. `finite_elements` adapts a query and validated controls to a library method. A residual-based Poisson pilot optionally refines a single mesh using the first case. Preview and execution independently regenerate it. Comparisons and sweeps reuse that final mesh, with separate trial spaces per method.

`representation.Native` maps native coefficients to vertices for compatibility and to a dyadically refined mesh for visualization. Basis reconstruction uses the original mesh and order. The data-only NPZ archives include the original coefficients, mixed flux, trace and local indicators when applicable. Vertex arrays alone generally lose interior information. `Solution.at`, `on_grid`, `integral` and `finite_element` use the native representation. Display and file-grid samples are separate observations.

## Shared polynomial operators

A method choice combines a space, flux or variational form, polynomial degree and time or linear solver. A single `cg` or `dg` choice covers all supported polynomial degrees for a model. Basis functions, cell and facet quadrature, orientations and DOF maps derive from the requested degree. On a line the H¹ and L² Lagrange spaces use Gauss–Lobatto nodes from degree seven by default. Local evaluations use barycentric interpolation, including load, probe and archive reconstruction. A tabulation at common reference sites can serve an entire batch of cells.

- [Linear advection](../../src/scientific_solvers/fem/transport.py) uses a consistent mass, SUPG test perturbation or a DG flux with upwind or central traces. Explicit Taylor stepping uses a polynomial whose degree is a multiple of four above p. An implicit midpoint option is also available. Graded CG lines use a continuous interior penalty for the explicit scheme. Periodic Basics data are interpolated at the native nodes or integrated as cell averages for DG0. The benchmark supplies a P1 interpolant. Open lines use a prescribed incoming state and interior outflow.
- Continuous mass factors are reused. For DG, affine elements share a reference inverse up to the physical volume. Small, repeatedly applied affine maps can combine Taylor terms once by Horner evaluation. For sufficiently high degrees a blocked polynomial evaluation reuses scaled powers with inverse binomial weights. This bounds the number of stored powers and avoids factorial overflow. Size and step thresholds keep the stage recurrence for large or infrequently used maps. NOEM uses the same advection form with a reduced mass solve.
- CG diffusion assembles cell stiffness and constrains essential trace values. DG uses interior penalties, material weights and weak boundary data. Poisson and Darcy share these forms. Static condensation, mixed, trace, spline and tensor formulations are available through the same query adapter.
- [Heat and wave equations](../../src/scientific_solvers/fem/dynamics.py) support the usual second-order methods and [Radau IIA](../../src/scientific_solvers/fem/collocation.py). The latter uses a coupled banded structure on lines or a complex Schur reduction to shifted spatial solves in higher dimensions. For s stages the temporal order is 2s−1. The degree drives the stage count.
- [Smooth scalar conservation](../../src/scientific_solvers/fem/conservation.py) accepts a physical flux and wave-speed bound on periodic lines. For Burgers use a quadratic flux, quadrature through degree 3p−1, consistent mass, Rusanov DG traces and implicit viscosity. Nonlinear stage iteration has a convergence check and a finite iteration budget. The smooth Basics problem and optional periodic PDEBench Galerkin scheme differ in data and viscosity conventions.

### Stabilized balance laws

For the remaining nonlinear problems and the graph option for Burgers, `numerical.Space` uses Bernstein coefficients in the same polynomial space as the nodal FEM library. On each simplex with measure V and `q = binomial(p+d,d)` functions, each Bernstein basis function has integral V/q. This supplies positive row sums at every degree. Degree one has the usual consistent mass `V(I + 11ᵀ)/(q(q + 1))`. Higher degrees use exact products of multinomial coefficients for mass and derivative moments.

CG identifies shared and periodic DOFs. DG keeps independent coefficients on each cell and pairs traces by the common facet orientation. Linear input fields are elevated in polynomial degree. The Basics Burgers profile uses native interpolation followed by a change of basis. The output maps primitive control values back to nodal Lagrange coefficients before archiving. Stabilization, lumping, limited input resolution and temporal order can affect convergence independently of the trial space.

- **Reactions.** Scalar logistic growth is exact over the reaction substep. Two-species kinetics use explicit source updates. Diffusion uses an implicit solve. Sorption freezes the nonlinear storage coefficient during each step. The right outlet adds a Robin term.
- **Nonlinear transport.** Mass-lumped updates use conservative paired graph dissipation with local wave speeds. For Burgers, gas and shallow water, one eighth of the initial graph viscosity enters the continuous implicit form and the same term is added back on the right. The one-stage DG updates use the same filter. The two-stage DG update uses a conservative cell mass correction. Burgers diffusion and incompressible viscosity are implicit. Compressible flow uses PDEBench's density-weighted directional viscous flux and its work. DG uses paired incomplete interior-penalty tractions for this explicit term. Open faces use the interior flux. A wall for shallow water uses a reflected flux.
- **Periodic gas and shallow water.** Use two-stage Runge–Kutta in conservative variables. Continuous elements filter the stage increment through the lumped mass plus the initial graph term. A normalized, twice-applied graph Laplacian damps unresolved modes. DG integrates the Rusanov jump with the exact trace mass and applies a cellwise mass correction. Steep density, pressure and velocity jumps increase the weight of the first-order graph dissipation and of lumped DG mass. See the [stage definitions](#wave-stages).
- **Pressure constraint.** The incompressible predictor evolves velocity and tracer with fixed forcing weighted by tracer. A continuous pressure test of the same degree then projects velocity in the lumped metric. Boundary velocity is fixed on no-slip walls. The pressure system pins one gauge value and adds a small Laplacian stabilization to control unresolved modes. The returned correction is centered and divided by the time step. Pressure is sensitive to resolution and stabilization. Use the reported weak-divergence residual as a discrete diagnostic.

A requested `dt` is an upper bound. Observation intervals are divided into integral steps, with further dyadic reductions for changing wave speeds, explicit viscosity and nonlinear sources. Matrix factorizations are reused at repeated step sizes. Nonfinite states, dry cells and the absence of an admissible positive wave stage terminate a solve. A step budget prevents an accidental unbounded run. The workbench previews the first case's initial stability estimate. Later nonlinear states can change the step count. Conservative stabilization can smear shocks or vortices. Smooth advection and Darcy refinement tests do not imply the same order at a discontinuity.

### Viscous gas flux

For velocity component i and direction j the [published generator](https://github.com/pdebench/PDEBench/blob/4ff3e3a4aa1561721b5571fa3a048a0a463e0568/pdebench/data_gen/data_gen_NLE/CompressibleFluid/CFD_multi_Hydra.py#L416-L573) uses kinematic coefficients. The weak method integrates the directional flux

```math
D_{ij} = \rho\big(\eta+(\zeta+\eta/3)\delta_{ij}\big)\partial_j u_i,
\qquad F^E_j = \sum_i u_i D_{ij}.
```

There is no sum on j in the first expression. The coefficient is 4η/3 + ζ along a velocity component's own direction and η in transverse directions. No mixed derivatives enter. For P1 fields, cell gradients are constant. Integrate the linear density and the quadratic product of density and velocity exactly in the volume terms. At higher degree, take derivatives through the degree-(p−1) Bernstein lattice. Integrate the volume terms through degree 4p−2, then elevate gradients back to degree p at the trace. One paired traction and work transfer is shared by the two neighbors. The linear face term uses lumping and higher degrees use the facet mass. Opposite DG trace loads cancel, including the corresponding work. The time bound accounts for local density ratios, affine gradients and the penalty. Simultaneously multiplying density and pressure by one positive constant must preserve velocity and the admissible time step. Tests check this invariance as well as the weak work against linear coordinates.

### Linear work on larger flows

For linear continuous and neural-element gas solves in two and three dimensions with at least 2,048 continuous degrees of freedom before condensation, cache sparse cell averages and affine derivatives. This avoids assembling full cell-by-vertex traction tensors at each stage. If $B$ returns the nodal average per simplex and $q=d+1$, the exact cell average of a quadratic momentum product is

```math
\overline{\rho u} =
\frac{q(B\rho)(Bu)+B(\rho u)}{q+1}.
```

Here $B(\rho u)$ averages the nodal products. Transpose derivatives distribute the volume tractions and work to the test vertices. The same identity is used by the direct cell assembly on smaller complexes. DG additionally needs the interface tractions and retains its local assembly.

For large continuous gas filters, including the reduced NOEM form, first apply any trace constraints. Let $D$ be the diagonal of the free matrix $A$, $W=I-D^{-1}A$ and $r=\lVert W\rVert_\infty$. If the diagonal is positive and $r\le 1/8$, apply Jacobi sweeps to all load columns together. Start at $x_0=b=D^{-1}f$ and take $x_{k+1}=b+Wx_k$. The scaled residual in exact arithmetic is $W^{k+1}b$. Choose zero sweeps if $r=0$. Otherwise take

```math
k=\left\lceil\frac{\log(\epsilon/4)}{\log r}\right\rceil,
\qquad \epsilon=2^{-52}.
```

Each column must satisfy $\lVert b-x_k+Wx_k\rVert_\infty \le 128\epsilon\lVert b\rVert_\infty$. A failed residual check stops the computation. Other forms use a sparse direct factorization. The matrix alone sets this choice. Diagnostics count the assembled `iterative_forms` and `direct_forms`, and report `max_jacobi_sweeps`. The [measured comparison](../reports/pdebench.md#larger-flow-operators) uses short trajectories and identical time grids.

### Incompressible transport

Let $C_{ij}$ be the vector of weak derivative couplings, $v_j$ the velocity at trial node $j$ and $q$ any advected component. The difference between conservative flux divergence and the local divergence term gives the material update

```math
m_i\dot q_i=-\sum_j (C_{ij}\cdot v_j)(q_j-q_i)+\sum_j d_{ij}(q_j-q_i).
```

For the passive tracer choose $d_{ij}=\max(0,C_{ij}\cdot v_j,C_{ji}\cdot v_i)$. This is the least nonnegative symmetric exchange that makes each off-diagonal transport rate nonnegative. It vanishes when both flows are tangent to the coupling. The general wave-speed bound limits the explicit step by the reciprocal of the sum of outgoing rates. The tracer uses diagonal lumped mass. Its update is a convex combination up to roundoff and NOEM approximation error.

Velocity has implicit viscosity $\nu K$ with scalar unit stiffness matrix $K$. For this component use $\max(0,d_{ij}+\nu\min(0,K_{ij}))$ so that negative off-diagonal entries of the physical diffusion matrix already supply part of the damping. The velocity solve, tracer update and pressure projection have separate roles. The tracer bound does not imply a maximum principle for velocity or pressure.

### Wave stages

Use these stages for periodic gas and for shallow water with any supported boundary. For water use depth in place of density, hydrostatic pressure gh²/2 and wave speed √(gh) in place of sound speed. Only paired facets receive interior jumps. Wall and open fluxes enter separately.

Let `wᵢⱼ` be the norm of the transport coupling times the greater endpoint wave speed, `D` the weighted graph Laplacian, `d` its diagonal and `z = diag(d)⁺ Dq` for conservative state `q`. For each pair, start with the largest of the following three numbers, capped at one.

- The square of twice the absolute pressure jump divided by the sum of the two pressures.
- The same expression for density.
- The square of 0.6 times the velocity-jump norm divided by the sum of the two sound speeds.

Use the maximum over incident pairs at each node, then the greater endpoint value `αᵢⱼ` on each pair. The continuous dissipative exchange is

```math
w_{ij}\left[\alpha_{ij}(q_i-q_j)+\tfrac14(1-\alpha_{ij})(z_i-z_j)\right] .
```

DG uses the first term and adds a paired Rusanov flux with weight one minus the largest sensor on the facet. The analogous maximum over each cell blends a corrected update with the lumped one. Degree one uses the exact local inverse. Higher orders use one conservative defect correction to reduce amplification of high Bernstein modes. Internal exchanges cancel in the global conserved balances apart from algebraic residuals and roundoff. Boundary fluxes still contribute on nonperiodic domains. For NOEM the neural operator approximates the filtered continuous increment in each selected cell.

For water check positive depth. For gas check ρ > 0 and ρE > |m|²/2 for density ρ, total energy per volume E and momentum m. For an inadmissible finite candidate, blend toward the fully dissipative graph stage, halving the candidate weight until admissible. Use one weight across all nodes and components. After 24 halvings use the positive graph bound itself. If filtering destroys positivity of that bound, evaluate it with unfiltered lumped mass. An invalid bound stops integration. The diagnostics `limited_stages` and `unfiltered_stages` count both interventions. The checks apply to the evolving control states. They provide no entropy or convergence guarantee for shocks.

## Neural operators

The `neural` method applies a fixed-physics field operator to query inputs. Its key includes the equation, profile, coefficients, boundary, domain and end time. The key excludes sample, seed, filename and query mesh. A network stores normalization statistics, frequencies, a training-grid Gram matrix, pointwise and spectral weights, a time readout and a content fingerprint.

Spatial coordinates are normalized per axis. Integer harmonics wrap periodic axes and use an enlarged latent box on other axes. For real harmonic synthesis B, the raw analysis is P = BᵀW with normalized lumped quadrature W. A new mesh changes how the modes integrate. Let G = PB and G₀ be the first training grid's Gram matrix. The corrected analysis is

```math
P_* = P + (G_0-G)(G+rI)^{-1}P .
```

The implementation solves the small regularized system, with r = 0.1 in one dimension and r = 0.25 in higher dimensions. On the training quadrature the correction is zero. Learned complex channel matrices act on real sine and cosine pairs. Each block of a stack uses

```math
h_{j+1}=s_j h_j+\sigma_j(h_j W_j+b_j+K_j(h_j)),\qquad 0\le s_j\le1 .
```

The Fourier choice of K applies independent channel matrices between corrected analysis and synthesis. The branch/trunk choice computes a vector of learned coefficients from all corrected moments of the hidden features. At each vertex a learned function of the real harmonic features gives a basis vector of equal rank. Their elementwise product maps back to hidden channels. Both internal functions use tanh. A graph block pools the neighboring features and first directional moments using unit edge directions and normalized incident simplex volumes. Periodic equivalence classes pool edges after computing the directions on the physical simplices. The pointwise choice uses zero for K. The architecture requires at least one spatial block. A single head predicts all trained times after the supplied initial state. Additional saved frames interpolate in the encoded output coordinates.

`model.on_mesh(mesh)` prepares the analysis, synthesis and optional sparse graph operator once per mesh. The prepared predictor verifies mesh identity, accepts fresh inputs through the same solve contract and stores no query or target fields. Its lifetime is controlled by its caller.

Gas inputs and training outputs are scaled using only the initial field. Density and pressure use their initial lumped means, velocities use the sound speed at those means, and log sound speed enters the network as an extra feature. Prediction restores the original units. Pressure and density in gas dynamics and water height use log coordinates. The scalar reaction uses an arcsine square-root transform and sorption uses a square root. After decoding, applicable essential conditions are imposed explicitly. For periodic scalars with conserved mass the initial mean is restored. For periodic gases, mass rescaling, mean-velocity matching and a positive rescaling of internal and fluctuating kinetic energies match the initial mass, momentum and energy. Water mass is preserved for periodic or closed walls. These integral conditions provide no guarantee on local error. No FEM control participates in a neural prediction.

`fit_pairs` accepts authorized training examples on a primary mesh and optional additional mesh groups with the same physical time schedule. A minibatch uses a single mesh. `fit_operator` generates independent CG trajectories. The simulation workbench can train missing default models using 48 generated pairs on CPU. [The offline preparation script](../../scripts/prepare_models.py) uses a larger recipe with mixed meshes for four default fluid families. Training uses local seeds and PyTorch float32 on the requested device. Frozen parameters are detached, synchronized and copied to CPU float64. NumPy prediction loads data-only NPZ archives with schema, shape, physics and fingerprint checks. Use an externally retained digest with `FieldNetwork.load(..., expected=...)` for artifact identity. No training package is imported for core inference.

### Operator experiments

The [workspace](../operators.md) uses a versioned plan shared by Python, the CLI and the web server. The default quick fit retains its original Fourier format. A composed stack uses `scientific-solvers/operator/3` and binds its architecture into the model fingerprint. A simulation can pin a version with the optional `operator` field. This limits the request to one physics case and requires the neural method. The same physics key may have multiple saved or imported versions alongside a single default.

Each experiment has one immutable request, a mutable progress record and a bounded set of files. The controller checks size and device choices, then launches a separate worker. A trial publishes weights and numeric optimizer arrays before switching the record to the new epoch. Resume checks the settings, data, optimizer digest and model fingerprint. Fine-tuning copies the selected model and retains its normalization. The previous checkpoints stay owned by their original run.

The [data module](../../src/scientific_solvers/lab/data.py) uses explicit trajectory partitions. Only the training portion supplies optimizer batches. A separate validation objective selects the best weights. The ID and OOD development samples support repeated physical diagnostics. Comparisons match physics, mesh, times, query hashes and reference field bytes before computing deltas. A final run reserves a candidate and protocol before generating or reading final targets. It saves the weights, reports and available training evidence together. Local identity checks do not establish the training history of an imported file.

Training objectives average over output times and channels with normalized nodal volume weights. The relative objective uses the weighted norm of the residual divided by the square root of the normalized target energy plus `1e-8`. A zero residual has zero loss. The assessment path uses the [physical diagnostics](../operators.md#check-and-improve-a-model) including exact spatial integration of squared P1 fields. Reference fields never enter `predict`.

## Neural-operator elements

The `noem` method inserts two private vertices in each selected coarse simplex by two centroid splits. Exterior vertices remain part of the continuous trace, so two neighboring elements can share a face without extra constraints. A local neural operator is trained separately on normalized symmetric two-node forms and independent forcing. It learns a linear response to load and trace-induced forcing as a nonlinear function of interior coupling. The same operator is usable across the eleven PDEBench families. The inferred local matrix must be positive definite. Absolute normalized coupling above 0.985 raises an error.

Partition the full positive form A into retained t and interior i coordinates. For the learned inverse response R and load f, define the trace lift T and offset d in that ordering.

```math
T=\begin{bmatrix}I\\-R A_{it}\end{bmatrix},\qquad
d=\begin{bmatrix}0\\R f_i\end{bmatrix},\qquad
(T^TAT)u_t=T^T(f-Ad),\qquad u=Tu_t+d .
```

Only retained variables enter the reduced factorization. The operator is reused for mass and implicit positive subproblems. Transport, source evaluation and the incompressible pressure constraint still use the full field. The recorded interior defect is the maximum absolute algebraic residual on private vertices. An independent CG control uses exactly the same refined mesh and prolonged inputs. Large absolute differences reflect disagreement with this control. They say nothing by themselves about the error against the continuum solution.

This simplex construction is an experimental extension of [the original NOEM idea](https://www.nature.com/articles/s43588-026-00974-2). Its two-node response has a deliberately small training domain. No speedup, paper-level reproduction or universal nonlinear approximation is claimed. The [specialized NOEM guide](noem.md) covers reusable line, rectangular and perforated motifs.

## Local workbench and evidence

The [language switch](../workspaces.md#language-and-search) selects Simplified Chinese or English. Only the browser knows the preference. The [display module](../../src/scientific_solvers/workbench/static/language.js) updates text, native menus and accessible names without rebuilding forms. It keeps original text on live nodes in weak maps. Plot exports use the active language, while menu values, user-defined names, serialized setups, data tables for download and model identities stay fixed.

Schemes, Orchestrators and Benchmarks each have six stages for configuring and inspecting a simulation. Operators keeps its five-stage experiment loop. The shared study engine supports single runs, sweeps of one physical coefficient, multiple input realizations, mesh refinement and polynomial degree studies. The workbench, CLI `study` and Python `run_study` share the `studies` package. Python and the CLI run the same case worker in process and need no HTTP listener. Both publish a ZIP to a new path only after writing it completely. The workbench adds preview, process management and interactive controls. Simulation imports and requests are normalized by the same server-side problem and mesh checks. Saved field JSON opens separately for read-only inspection. The browser checks the field labels, mesh indices, shapes and finite values and retains the prior study. A neural job checks the model format, content digest and physics before launch and again in the worker. An invalid existing artifact is never overwritten by the workbench. Computation runs in a child process. The parent reports progress through polling, terminates a requested job and retains already completed cases. Each forward result is saved before beginning its optional CG control. Control progress is reported separately. An interrupted or unavailable comparison leaves the simulation accessible. Stored solutions, point probes, field tables, time playback and 3D sections all use the same connectivity. The last 20 jobs are available until shutdown. A batch ZIP contains one NPZ per completed solve, setup JSON and a summary. A convergence ZIP adds a table of errors, reference norms, mesh diameters and empirical orders. Both study modes require a known analytic solution. Mesh refinement uses generated grids and estimates the order from the measured diameters. A degree sequence can also use an imported grid. It fixes the mesh, records the problem size and omits the mesh slope. Local weights live outside that temporary result store.

The [view serializer](../../src/scientific_solvers/workbench/display.py) also serves `save_view` and the CLI's `--view` option. With `?reference=1` the HTTP handlers include analytic modes or integrated errors only for eligible fields. A browser can evaluate the fixed set of modes at arbitrary probes after exporting the field. The solver does not consult the reference to choose a step or correction.

### Multiple methods in one study

The [study protocol](../COMMANDS.md#four-workspaces) records three kinds of numerical participation. A classical formulation binds to its degree. A neural participant binds to its field operator. A strategy binds to a scheme and field operator or to its NOEM region. The study records resolved fingerprints at submission for fixed physics. A parameter sweep resolves models for each case and records the actual versions in diagnostics. Content-addressed recipes store a single configuration and do not contain any executable weights.

The optional `methods` list carries two to four distinct runs in display order. A label such as `dg@3` disambiguates two degrees of the same formulation. The solver receives the method ID `dg` and an integer degree. Redundant entries and conflicting degrees are rejected. A scalar `method` continues to select a single solver. Each case loads one immutable `Inputs` on the shared coarse mesh. A thread pool in the child process dispatches the chosen methods and joins them before the next parameter value. The parent still accepts one active job. Simulation resolves compatible frozen weights for each configuration before prediction. An explicit trip to Operators handles training. A supplied step bound reaches only the time integrators. A supplied region reaches only NOEM. The input labels used in training and optional offline reference observations stay outside this path.

A benchmark may include several model versions or gate settings. Keys such as `neural~2` and `agreement_gate~2` distinguish participants in saved comparisons. A routed field retains the actual solver method, topology and evaluation basis. Its strategy, participant identity, decision score, rule, action, reason and component times are diagnostics. The input strategy uses the spatial quadrature of the channel mean of squared standardized features, followed by a square root. The agreement strategy integrates the squared discrepancy over the domain and trapezoidally over saved times. Both use the same fixed inputs and model features as direct inference.

Every saved result has a stable zero-based slot `case * method_count + method_position`. The parent exposes the file after the worker finishes saving. A partial failure leaves other slots intact. Progress averages method fractions within a case, then counts completed cases equally. Stopping terminates the child and all its threads. A failed method is identified by its case and name. The archive only includes finished results. Single-method filenames retain their earlier spelling.

The result view uses `comparison.MatchedFields` for two or more completed siblings. It checks case metadata, source identity where recorded, exact time arrays, coarse mesh fingerprints and the selected NOEM refinement. The group runner guarantees the common generated query. External callers must provide the same generated input to every solve. A single decoded case is cached on the server. Each chart request supplies one component and time, with cell-local values, norms and pairwise distances. The browser keeps a bounded frame cache and cancels superseded requests. The displayed baseline is a presentation choice.

On a simplex with `q = d + 1` vertices and scalar P1 values `v_i`, the integral of the square is

```text
|K| ((sum_i v_i)^2 + sum_i v_i^2) / (q (q + 1)).
```

For NOEM the comparison partition follows both centroid splits. Subdividing another P1 method evaluates its affine trace at each new centroid by averaging the vertices of that parent alone. This preserves the integral and both traces of a DG jump. The same quadrature formula applies to the signed difference. A shared point probe evaluates barycentric coordinates on a common cell. The native fields remain unchanged for inspection and export.

When any native method participates, evaluate each original polynomial directly on the common integration cells. Integrate squared norms and differences by positive simplex quadrature through twice the highest total degree. Tensor and unit-weight identity spline degrees add across axes. When an analytic comparison is requested, a higher quadrature rule also integrates the exact solution and the errors. Numeric profile parameters allow evaluation at the current cursor position. A separate display subdivision controls image resolution. Probes and local resampling use the original polynomial on the selected side. The comparison view shares normalized viewport coordinates across panels and renders each mesh overlay with its own solver boundaries. Zoom changes neither the norm nor the saved solution.

### Interpretation

Action, execution and validation stay separate. A confirmed run records execution success and leaves accuracy unverified. Optional CG comparisons report absolute, reference and relative L² norms per component. A zero reference produces an undefined relative value. A near-zero reference can make relative differences misleading. A separate action after solving reads one HDF5 observation on demand. Each HDF5 input carries its original sample number, transfer convention and digest through prolongation, prediction and saving. The offline file comparison verifies all unprojected input fields and coordinates against that digest and checks that the physical preset still applies. It interpolates saved predictions to the observed time if needed and refuses extrapolation. A missing observation leaves the completed solution available. Output includes a mesh integral and a separate RMS difference at the original file coordinates. `Solution.on_grid` bounds the candidate search by each simplex's coordinate box and processes up to 65,536 candidate pairs at a time. Barycentric evaluation uses the original connectivity. A DG value on a shared face is the arithmetic mean across incident traces only for the grid sample. The mesh integral retains all traces separately. Neither path changes the chosen method. See `docs/context/experiments-and-evidence.md` in a full checkout for the separate study evidence rules.
