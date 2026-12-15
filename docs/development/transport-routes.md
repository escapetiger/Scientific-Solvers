# Periodic transport integration

[Solver](../../src/scientific_solvers/coordinated_transport.py) · [PyTorch provider](../../src/scientific_solvers/_transport_torch.py) · [Paired exercise](../../scripts/transport_comparison.py) · [Benchmark](../benchmarks/transport.md)

## Representation and time

Use `solve_transport(p, method, predict=..., gate=...)` on CPU. The output owns P0 cell averages with physical edges and times. The independent classical implementation needs NumPy. The optional operator provider receives a region index, the full physical edge tuple, ordered periodic cell indices and requested physical times. Return an owned C-contiguous float64 array of shape (time, requested cell). The bridge evaluates the trained multipliers with the requested rows of the analytic cell-average basis without gradients. It explicitly copies the result from detached CPU storage.

Use N=512 uniform cells of width h=L/N. The initial data are projected to cell averages, including the additive third harmonic when present. The time step k=0.25/M uses the smallest positive multiple of four M satisfying 0 < |c|k/h ≤ 0.5. Observe at steps 0, M/4, M/2 and M. Additional step counts can be tested on the classical route. The calibrated policy fixes the original step rule.

## Conservative updates

Every face flux F_i is oriented to the right of cell i. Both regions advance using the same immutable old state. Write r=k/h, U_i for old averages and λ=cr. Cell indices are periodic. The update is U_i + r(F_{i−1} − F_i). Compute all faces before changing either half. The classical upwind flux is cU_i when c is positive and cU_{i+1} otherwise. The standalone operator predicts the four physical observations directly.

The hybrid predicts cell averages at all physical midpoints in time, separately on the two halves with a one-cell halo at each end. Both compute the centered neural flux c(v_i+v_{i+1})/2 at each shared face. Check both halo pairs and both duplicate fluxes to 1e-10. Average the two admissible values at each interface into one shared flux, or discard the incompatible pair.

For stability, compute the upwind candidate W from the old state and the raw flux increment D relative to that update. Select the largest θ in [0,1] satisfying ‖W + θD‖² ≤ ‖U‖² by solving the quadratic. Apply the same coefficient to every face flux deviation. This step explicitly costs an upwind flux and a full low-order update. It can reduce the influence of a neural forecast. Record θ and use the cumulative **unfiltered** ‖D‖/‖U‖ as the indicator. At each step verify finite energy, mass drift, discrete energy growth and the left-half mass balance to 1e-12. Verify the integrated cellwise balance at the final time. The two integrated interface transfers retain their signs.

[Calibration](../../research/contracts/transport-calibration.json) fits one maximum post-initial error and one aggregate indicator per designated trajectory. The rank-62 excess-error margin on 64 groups was zero after clipping below at zero. The cutoff remained 0.05, accepting 63 complete forecasts with no calibration misses. This empirical result does not guarantee accuracy after a partial prediction and restart.

Outside support, or on first rejection, switch the uncommitted suffix to one bounded numerical flux correction. Form the Lax–Wendroff flux C_i = c((1+λ)U_i + (1−λ)U_{i+1})/2. Limit the neural deviation from C_i to one quarter of |F_upwind − C_i| at that face. With invalid proposals use C_i alone. Apply the same conservative energy filter. The corrected control executes this rule globally at all steps without a gate. A failed correction switches the remaining suffix to pure upwind. A failed fallback leaves a diagnostic prefix with no final field. No retry advances the clock. The direct-acceptance ablation always uses partitioned correction. The single-region ablation uses the same policy with all faces in one region.

## Results and limits

Run the exact commands in `research/evidence/S22/check-01.md` in fresh private namespaces. The [development report](../../research/contracts/transport-routes.json) separates eight validation trajectories, six methods and eight interventions. Maximum continuous relative errors take the worst post-initial checkpoint with 12-point quadrature checked against 8. The comparison below includes first calls and excludes provider loading.

| Method | Maximum relative error | Median query ms |
|---|---:|---:|
| Upwind | 0.006200 | 7.48 |
| Neural | 0.034683 | 1.08 |
| Corrected | 0.003929 | 18.12 |
| Hybrid | 0.012981 | 18.29 |
| Direct acceptance disabled | 0.003929 | 18.44 |
| Single region | 0.012981 | 15.17 |

Global and partitioned outputs agreed in each matched algorithm pair. The hybrid accepted all eight trajectories, with median time-averaged proposal weight 0.800. The maximum errors were 0.004974 for negative velocity and 0.012981 for positive velocity. Maximum hybrid mass drift was 1.67e-16 or less, integrated cell imbalance at most 3.61e-16 and maximum observed CFL below 0.500. Hybrid queries cost more than upwind here. The correction control was more accurate on these examples.

For each sign the interventions independently corrupted the middle face or the periodic seam, then tested two levels of exhaustion by perturbing a tentative update. All retries acted on step 71 of 140 for the selected negative velocity and 113 of 224 for the positive velocity. The failed runs retained three trusted observations through t=0.125. The interventions are separate from observed nominal failures. This evidence is limited to short smooth periodic trajectories.
