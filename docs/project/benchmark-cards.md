# Three benchmark cards for Stage 1

S02 · R02 and R05 · 14 December 2026. These cards apply the [bounded v1 specification](../benchmarks/README.md) to the [draft test conditions](test-conditions.md). They leave final case counts, resolution, hardware, tolerances and client agreement open. Each question compares the four routes on the same physical queries.

## Shared design

Use nondimensional coordinates, time and field values. In dimensional terms the elliptic source scales as conductivity times field per length squared, heat diffusivity as length squared per time and signed speed as length per time. Map $x=L\xi$ with $0\leq\xi\leq1$. For rectangles $y$ stays in $[0,1]$. Both measures acquire a factor $L$, the first spatial derivative a factor $1/L$ and the second a factor $1/L^2$. The full physical norm of a mapped constant one is $\sqrt L$ in each family.

Take $A\in[0.5,1.5]$, $\beta\in[-0.25,0.25]$, $L=1$ and zero offsets in distribution. For each OOD column below change only that axis. Rectangle width and periodic length vary without changing topology. A mesh refinement, time subdivision, crop or repeated run retains its parent's group and population. Use independent physical groups for training, validation, calibration and each final population. Keep all [pilot identities](../benchmarks/dataset-protocol.md) outside final tests. Runtime never uses the analytic reference.

| Family | Parameter OOD | Condition OOD | Geometry OOD | Incompatible with this card |
|---|---|---|---|---|
| Poisson | $\kappa\in[0.25,0.4]\cup[2.5,3]$, balanced branches | $b\in[0.25,0.5]$, unchanged forcing | Rectangle $L\in[1.25,1.5]$ | Holes, heterogeneous conductivity or unit-square-only assessment on a rectangle |
| Heat | $\kappa\in[0.15,0.2]$ | $b\in[0.25,0.5]$ on boundary and initial profile | Rectangle $L\in[1.25,1.5]$ | Moving boundaries, incompatible initial trace or unchanged unit-square decay rates |
| Transport | $1.5\leq\lvert c\rvert\leq2$, balanced signs | $\gamma\in[0.25,0.5]$ in the initial profile | Period $L\in[1.25,1.5]$ | Inflow boundaries, obstacles, shocks or a triangular P1 field |

## Elliptic · Poisson

Can the diagnostic detect a poor proposal when changing conductivity alters the solution at fixed forcing? Use the [Poisson specification](../benchmarks/poisson.md) with constant $\kappa\in[0.5,2]$ on $(0,L)\times(0,1)$, Dirichlet trace $b$ and no initial data. Define $\phi_m=\sin(m\pi x/L)\sin(\pi y)$ and $\lambda_m=\pi^2((m/L)^2+1)$ for $m=1,2$.

$$
-\kappa\Delta u=A(\lambda_1\phi_1+\beta\lambda_2\phi_2),\qquad
u_{\rm ref}=b+(A/\kappa)(\phi_1+\beta\phi_2).
$$

Check $-\Delta\phi_m=\lambda_m\phi_m$ and the boundary trace. Independently compare the continuous norm to the identity below with $a_1=A/\kappa$ and $a_2=\beta a_1$. Score P1 fields in physical coordinates. The existing uniform unit-square validator rejects stretched grids.

## Parabolic · heat

Does recovery prevent errors from growing across checkpoints, including a nonzero ambient temperature? On the same rectangle take $\kappa\in[0.01,0.1]$, trace $b$ and $u(0)=b+A(\phi_1+\beta\phi_2)$. The [heat specification](../benchmarks/heat.md) gives

$$
u_t-\kappa\Delta u=0,\qquad
u_{\rm ref}(t)=b+a_1(t)\phi_1+a_2(t)\phi_2,\qquad
(a_1,a_2)=A(e^{-\kappa\lambda_1t},\beta e^{-\kappa\lambda_2t}).
$$

Each mode satisfies $a'_m=-\kappa\lambda_m a_m$. Check the initial trace and decay of the fluctuation $u-b$. For both rectangular families, orthogonality and the nonzero mean of the first mode give

$$
\|u_{\rm ref}\|_2^2=L\left(b^2+8ba_1/\pi^2+(a_1^2+a_2^2)/4\right).
$$

## Hyperbolic · periodic transport

Does a partition preserve direction and mass when a new harmonic enters the initial data? Use [periodic transport](../benchmarks/transport.md) on $[0,L)$ with $0.5\leq\lvert c\rvert\leq1.25$, balanced signs and phase $\varphi\in[0,1)$. Write $\theta=2\pi((x-ct)/L-\varphi)$. Prescribe the following profile at $t=0$ and use its characteristic translation for assessment.

$$
u_t+cu_x=0,\qquad
u_{\rm ref}=A(\sin\theta+\beta\sin2\theta)+\gamma\sin3\theta,\qquad
\|u_{\rm ref}\|_2^2=\tfrac L2(A^2(1+\beta^2)+\gamma^2).
$$

Integrate each mode over the physical cell for the initial average. Compare a P0 field to the continuous translated profile, retaining projection error. Translation preserves the norm and zero mass. Reversing sign changes the upwind direction within the same population.

**Implementation correction.** The previous generator and partition initialization multiplied the additive third amplitude by $A$. That changes the problem for $\gamma\ne0$ and $A\ne1$. The correction follows the existing v1 condition definition. Before reuse, regenerate affected fields and downstream evidence under a new source digest. Leave historical artifacts intact. Earlier checks at $A=1$ could not detect this defect.

## Measurement and next checks

Compute $E=\|u_h-u_{\rm ref}\|_2$ and $N=\|u_{\rm ref}\|_2$ using physical measures. Report $E/N$ only for $N>10^{-12}$. Retain available absolute errors and mark missing or near-zero ratios unverified. For transients record times 0, 0.0625, 0.125 and 0.25. Score the maximum positive-time relative error, reporting initial projection and the [weighted trajectory diagnostic](../benchmarks/README.md) separately. Keep failures in scheduled counts. A missing required checkpoint prevents a passing trajectory.

The [executable checks](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/tests/test_benchmark_design.py) exercise the development sampler, near-zero handling, incompatible geometry, rectangle identities, cell integrals and both velocity signs. S05–S07 still need method-specific refinement and failure evidence. No population accuracy, speedup or final-test claim follows from these checks.
