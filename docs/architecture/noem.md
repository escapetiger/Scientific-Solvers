# Neural-operator elements

These specialized Python examples retain the original independent motif experiments. For PDEBench and the English workbench, see [simplex neural elements](overview.md#neural-operator-elements). The full checkout contains measurements on the earlier release in `docs/reports/noem.md`.

In a heterogeneous domain the expensive part can be a motif that occurs many times. Train its local solution as a function of its boundary values. Place the resulting neural-operator element (NOE) next to ordinary finite elements or copies of itself. Solve for the unknown boundary values together with all remaining degrees of freedom. Reconstruct the interior from the frozen map. A new surrounding domain or new boundary load then needs another global solve and can reuse the same local operator.

This is an independent implementation of the neural-operator element method (NOEM) in [Ouyang, Shin, Liu and Lu, Nature Computational Science 6, 417–429 (2026)](https://www.nature.com/articles/s43588-026-00974-2). Equations (1) and (2) give the mixed representation and energy, (8) motivates exact boundary matching, and (10) gives stationarity. Here hard traces, random nonlinear features, fitted readouts and small Galerkin systems exploit the structure of the chosen PDEs. The named physical examples, deviations and control experiments are in the earlier NOEM report. These are development methods for serial CPU use.

## A trace is a global unknown

```mermaid
flowchart LR
  subgraph Offline
    G["Sample local boundary and load data"] --> B["Solve the isolated motif"]
    B --> F["Fit a local operator"]
    F --> D["Frozen weights + digest"]
  end
  subgraph Online
    D --> R["Evaluate trace and load responses"]
    R --> N["NOE blocks"]
    P["Physical problem and layout"] --> N
    P --> C["Ordinary P1 blocks"]
    N --> H["Assemble shared unknowns"]
    C --> H
    H --> S["Solve for free values"]
    S --> U["Reconstruct interiors"]
    U --> A["Check omitted rows and observe field"]
  end
```

The value at a shared corner or edge node has one index, even where four elements meet. Every element reads the same value there. Edge interpolation is P1 on both sides, so matching nodes give a continuous trace on the entire edge. Flux continuity is weak, through balance of the assembled first variations. Local gradient jumps can remain on a finite mesh.

For linear equations write a local trial vector as `u = T g + d`. Here `g` is the vector of retained nodal values on this element. A P1 block has `T = I` and `d = 0`. A neural block has identity rows at its sensors and a learned interior. Its data-dependent offset vanishes at every sensor. For a fixed query the energy and its derivatives are

```text
J(g) = ½ (Tg+d)ᵀ A (Tg+d) − bᵀ(Tg+d)
∇J   = Tᵀ [A(Tg+d) − b]
H    = Tᵀ A T
r    = Tᵀ (b − A d)
```

Scatter `H` and `r` into shared global coordinates. Add wall terms, lift prescribed values and solve the free block of `H c = r`. The quadratic permits a direct Newton step. The offset term in `r` matters for a learned inexact extension. Only the reduced matrix is factored. Applying the original local matrices afterwards checks equilibrium without solving for the removed variables.

## Try a matched pair

Run from the root with `PYTHONPATH=src`. The fitted operator can be reused across multiple global problems.

```python
from scientific_solvers.diffusion import Poisson
from scientific_solvers.fields import P1Mesh
from scientific_solvers.neural.patch import fit_patch
from scientific_solvers.numerical.noem import patch_samples, solve_poisson

model = fit_patch(patch_samples, seed=3702)
mesh = P1Mesh(1.3, 32)
problem = Poisson(1.3, 0.25, lambda x, y: 1 + x * y, lambda x, y: x - y)
tiles = (5, 6, 9, 10)
field, info = solve_poisson(problem, mesh, patches=tiles, operator=model)
control, base = solve_poisson(problem, mesh, patches=())
assert info.discrete_pass and base.discrete_pass
assert info.network_calls == 1 and base.free - info.free == 4 * 49
print(base.free, info.free, field.at(0.7, 0.6), control.at(0.7, 0.6))
```

At 32 subdivisions the mask is a four-by-four grid. Physical y increases upward. Starting at the lower left, the first row is `0,1,2,3` and the last row is `12,13,14,15`.

## Four mappings

| Physical problem | Offline data | Online use |
|---|---|---|
| [Line](../../src/scientific_solvers/numerical/bar.py) | [Two fitted shape functions](../../src/scientific_solvers/neural/elements.py) for one positive conductivity | Arbitrary sequence of ordinary and neural intervals with constant load on each |
| [Poisson and heat](../../src/scientific_solvers/numerical/noem.py) | [Geometry and mass conditioned operator](../../src/scientific_solvers/neural/patch.py) on a reference lattice | Paint any union of grid-aligned patches, with optional positive material factors |
| [Plate](../../src/scientific_solvers/numerical/perforated.py) | [Square-to-ring map](../../src/scientific_solvers/neural/ring.py) for one fixed insulated opening | Share one learned response across the openings of a square array |
| [Darcy](../../src/scientific_solvers/numerical/darcy.py) | Reuse the rectangular stationary weights | Couple ordinary pressure and locally transformed pressure through a nonlinear weak solve |

### Line

For `−(k u′)′ = f` on a segment of physical length `h`, write `t = (x−x₀)/h`, `q = h² f` and let `a,b` be its endpoints. The learned function uses

```text
u(t) = a + (b−a) p(t) + q s(t)
p(t) = t + t(1−t) w₁ᵀ tanh(W(t−c))
s(t) =     t(1−t) w₂ᵀ tanh(W(t−c)).
```

The two corrections vanish exactly at both endpoints. The derivative in physical coordinates divides the analytic derivative by `h`. The default teacher integrates the flux using eight-point Gauss quadrature per subinterval for 64 independent triples with 160 interior observations. A least-squares fit uses 80 fixed nonlinear features and two learned readouts. A 257-point conductivity fingerprint guards against accidental reuse with the wrong law. It cannot certify equality between sampled points. Energy assembly uses a separate 64-point rule by default and a tridiagonal solve. A positive right traction means `k u′`, whereas the two-dimensional wall convention below uses outward physical flux.

### Rectangles

The domain is `[0,L] × [0,1]` with `n` equal subdivisions per axis in normalized coordinates. Use `n` divisible by eight and a southwest-to-northeast diagonal. Learned tiles require `1 ≤ L ≤ 1.5`. Each tile has 8 × 8 cells, 128 triangles for quadrature and interpolation, 32 edge sensors and 49 interior nodes. The arrays `EDGE` and `INSIDE` in [elements.py](../../src/scientific_solvers/elements.py) use increasing grid index, x fastest. The ring below has a different ordering.

Set `a = L/n²`, the area of one cell, `κ` equal to the base diffusivity times the tile factor, and `ρ = 0` for Poisson or `a/Δt` for heat. On unit-spaced reference triangles with directional stiffnesses `Kx,Ky` and consistent mass `M`, define

```text
K = Kx/L + L Ky          A = κ K + ρ M
s = κ + ρ                z = ρ/s
A/s = (1−z) K + z M
b = a M f                for interpolated stationary forcing
b = ρ M u_old            for a zero-source backward Euler step.
```

With edge indices `E` and interior indices `I`, the target response `R` satisfies `(A/s)II R = [−(A/s)IE, I₄₉]`. Its first 32 columns map the trace, its last 49 columns map the scaled interior weak load. The online extension sets `T_E = I₃₂`, `T_I = R[:, :32]`, `d_E = 0` and `d_I = R[:, 32:] b_I / s`. A nodal source must first be integrated against the basis. Every heat step uses the full reconstructed previous field, including the removed nodes.

The numerical teacher constructs its triangles directly from physical coordinates. It samples 112 independent trace and load vectors for each of 32 × 68 parameter pairs. Chebyshev–Lobatto sites in `2(L−1)` and `1−log(1+19(1−z))/log(20)` include the limits. Training regresses the linear data response at each pair, projects the response snapshots by a randomized QR and SVD, and retains up to 80 learned spatial modes. Two fixed tanh feature banks of widths 24 and 42 plus constant terms feed a trained tensor readout. Its least-squares fit filters joint singular values at `10⁻¹⁰`. The response is linear in traces and loads, nonlinear in the two operator parameters. Only the weights and feature parameters survive.

An explicit affine lift reproduces constants and coordinate planes for their compatible loads. For the three columns `P = [1, x−4, y−4]` in lattice coordinates, add `(P_I − R [P_E; zP_I]) (P_EᵀP_E)⁻¹ P_Eᵀ` to the trace columns. The three boundary columns are orthogonal. This step uses geometry alone. The solver caches one evaluation per distinct normalized mass weight in the solve. No teacher, response table or local linear solve is needed at inference.

### Boundary conditions and time integration

- A flux pair in `fluxes` sets `−κ ∇u·n` on an entire side. Positive values remove heat. The other sides are prescribed, using initial nodal values for heat. At a mixed corner the prescribed value wins. The weak load integrates the flux on both endpoints of each edge.
- Pure-flux Poisson requires an area mean and compatible discrete data. With `adjust_load=True` the caller explicitly requests subtraction of a constant from the source. `load_shift` records this change. The solve fixes one node temporarily and shifts the result to the requested area mean. The operator must reproduce constants.
- For heat, factor once and reuse across equal steps. Require `steps % intervals == 0`. The output includes the initial condition, and the residual checks cover every internal step.
- For pure-flux heat the homogeneous learned space for a single step can omit the constant test function. Impose the known integral as one scalar constraint. Let `w` integrate the full P1 field and `m = Tᵀw` after assembly. Precompute `v = H⁻¹m`. For an unconstrained trial `c` set `λ = (Q_expected − wᵀd − mᵀc)/(mᵀv)` and update `c ← c + λv`. The expected integral is the initial one minus elapsed time times total prescribed outward flux. The projected residual includes `−λm`. The full P1 residual uses the original rows. Report the trial imbalance and final heat balance separately. The classical control solves its original system directly.

### Perforated plate

The reference element covers a square of side 0.8 with an insulated polygonal opening. Its 32 vertices lie at radius 0.15 along rays through 32 perimeter sensors. The outer ordering is counterclockwise from the lower left. Each of 24 radial layers supplies 32 field samples. A teacher on this triangulation solves 128 independent boundary problems. Eighteen tanh features plus a constant fit a matrix function `B(t)`. At relative depth `t` the output is `g + t B(t) (g − mean(g))`. The outer trace and constant states are exact.

The global solve couples those outer sensors to conventional surrounding triangles. Evaluate 25 layer matrices once for the motif, then reuse the resulting block across up to 100 holes. A single plate has side 1.6. Repetitions have pitch 1.5. Left and right temperatures are prescribed. Horizontal walls and openings are insulated. A finer classical check doubles angular, radial and exterior resolution for up to five holes per axis. The [plate example](../../examples/perforated.py) exports actual physical triangles and cellwise heat flux. Its offline viewer leaves the voids empty. The rectangular workbench renderer has no hole representation.

### Nonlinear Darcy flow

Let `p` denote pressure. An independent material mask sets `K=m/(0.1+|p|)` on selected tiles and `K=m` elsewhere, with `m>0`. Define the Kirchhoff potential `F(p)=sign(p) log(1+10|p|)`. It has derivative `1/(0.1+|p|)` even at zero. On a nonlinear neural tile, first transform its pressure trace, apply the stationary neural extension and invert pointwise with `F⁻¹(v)=0.1 sign(v) expm1(|v|)`. This reuses the weights without fitting any pressure labels.

Assemble linear and transformed contributions separately. The retained physical pressures `c` are shared across both materials. The free rows solve

```text
r(c) = H₀ c + H₁ F(c)
J(c) = H₀ + H₁ diag(1/(0.1+|c|)).
```

The Jacobian is generally nonsymmetric. Initialize by linear interpolation of opposing wall values. Factor the free Jacobian at each update. Test powers of one half from 1 down to `2⁻²³` for an Armijo decrease in the Euclidean residual norm. Terminate on normalized infinity residual at most `10⁻¹²`. A failed line search or exhausted iteration limit raises an error. Integrated outward flux equals minus the sum of the corresponding wall rows.

Flux on a nonlinear triangle uses the P1 interpolant of nodal potential. The displayed field interpolates nodal pressure. The matched full P1 control uses the same convention. A separate pressure-based Picard discretization in the audit measures the additional effect of this choice.

## Boundaries and diagnostics

The L1 [element contracts](../../src/scientific_solvers/elements.py) carry immutable Python tuples. L2 numerical modules take injected operators. L2 neural modules train with supplied observations or a callable teacher. Neither imports the other. The L3 workbench adapter and examples compose them. The workbench keeps the physical material mask independent of the editable approximation mask. No global backend change, GPU transfer, gradient recording or model fitting occurs during a solve.

The networks use CPU binary64 values. The patch and ring arrays are immutable little-endian bytes with bounded versioned headers. The line network uses canonical encoded data. Restore requires an expected SHA-256. Checksums identify data and detect accidental changes to one file. Keep the weights and receipt trusted. The preparation command refuses inconsistent existing outputs. Unavailable weights disable the neural route. Full P1 remains independently selectable.

| Diagnostic | What it can detect | Development limit |
|---|---|---|
| Projected residual | Failure to solve the retained equations, including any heat multiplier | ≤ 10⁻¹⁰ |
| Full residual | Unbalanced free rows after reconstruction, including every omitted node | ≤ 10⁻⁵ |
| Response defect | Largest absolute entry of the normalized local response equation error over every input column, or interior `K T` for a plate | ≤ 10⁻⁵ |

For linear rectangular solves, divide free-row infinity residuals by `max(10⁻¹⁴, ‖A‖∞ ‖u‖∞ + ‖b‖∞)` in the relevant coordinates. The full matrix norm uses a conservative sum of local absolute row sums. Darcy uses a fixed wall scale for iterations and the maximum pressure or potential magnitude with a row bound for the full check. The line returns free gradient, energy and reactions separately. A failed discrete test stays visible. Execution, discrete consistency and error against an independent reference are distinct observations. Inspect the measured limits in the earlier report before extending any of the trained domains.
