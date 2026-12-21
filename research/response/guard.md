# Conditional error check for periodic transport

Follow-up declared on 21 December 2026 after the [fault experiment](faults.md). The previous system met the proposed 5% and 10% goals on all 1,920 calls. The bias and recovery variants of transport missed the additional reference-quality goal on 105 and 75 of 128 trajectories respectively. Keep the primary results and the first recovery comparison frozen. Investigate these two failure modes in a separate product extension.

## Algorithm and assumptions

Assume a real periodic initial condition with known Fourier bandwidth $K<N/2$ and exact averages on $N$ equal cells. A discrete spectrum does not prove that the underlying continuous data has no higher frequencies. Require the caller to state the bandwidth, reject incompatible observed spectra and refuse undefined relative errors. Use a constant signed speed and a fixed period. The method is independent of the model, weights, fitting and diagnostic calibration. It does not evaluate the analytic time-dependent solution.

Write $Y_m$ for forward-normalized DFT coefficients of the initial averages and $V_m$ for the candidate averages at time $t$. Use nonnegative indices with weights $w_m=2$ except at zero and the even-grid Nyquist frequency, which have weight one. Integrating a mode over a cell introduces a shift in phase and the factor $s_m=\operatorname{sinc}(m/N)$ with NumPy's normalized sinc. Parseval gives the squared continuous RMS value

$$E=\sum_{m=0}^K w_m |Y_m/s_m|^2.$$

The norm on the physical period is $\sqrt{LE}$. The projection onto cell constants is orthogonal. Its squared error divided by $L$ is bounded by

$$B=\sum_{m=0}^K w_m |Y_m/s_m|^2 (\pi m/N)^2/3$$

because $1-s_m^2\le(\pi m/N)^2/3$. Thus the estimator accounts for variation within each cell before measuring the represented modes.

Advance each input coefficient for the diagnostic only by a fourth-order Runge–Kutta polynomial $R(z)=1+z+z^2/2+z^3/6+z^4/24$. For $\omega=2\pi mct/L$ set $q=\max(1,\lceil8|\omega|\rceil)$ and $h=\omega/q$. The magnitude squared of $R(-ih)$ is $1-h^6(8-h^2)/576$, at most one for $|h|\le1/8$. The integral Taylor remainder on the imaginary axis bounds a single step by $|h|^5/120$. Telescoping products of contractions gives a total absolute modal error at most $D_m=|Y_m|q|h|^5/120$. Set $Z_m=Y_m R(-ih)^q$ by integer powering. Above the declared band set $Z_m=D_m=0$. For any proposed P0 field, a per-frame upper estimate in real arithmetic is

$$\left[(B+\sum_m w_m (|V_m-Z_m|+D_m)^2)/E\right]^{1/2}.$$

This bounds each returned field relative to the continuous solution, under the stated input assumptions. Full precision, rounding and the bandwidth assumption are separate limitations. No phase translation, future reference, stored label or analytic target is evaluated at decision time.

## Additional protocol

1. Preserve all chosen models, fitted policy and partition exchange. For transport run the archived solver's existing `no_fallback` variant to generate a candidate with at most one correction. An unavailable candidate or any frame whose estimate exceeds the query budget selects exactly one independent DG P1 solve. Recheck that solve after projection to P0. If the second check fails, raise an error with no approved field. Propagate cancellation and timeouts. Never run two fallbacks.
2. Require an estimated ratio at most 0.005 on the two-mode card, including high speeds and geometry changes, and 0.01 when the prescribed additive third harmonic is present. Use the same rule for all checkpoints, including zero. These cutoffs use physical input structure only. Preserve the predeclared project score separately. Test the estimator on phase reversal as well as amplitude changes. Add cases with missing input bands, spurious high frequencies, even and odd grids, non-unit periods, near-zero inputs and insufficient budgets.
3. Reuse 128 transport cases from `reference-1` for matched comparisons with the five fault states. Add reversed predicted speed as a sixth intervention, leaving the actual numerical speed unchanged. Use another 32 independent inputs per population under `response-20261221:guard-1` with the same sampler and exclusions. Retain all six interventions on all 256 cases. The new draw is for evaluation only. Also check unchanged predictions, prior controls, corrected results, complete hybrid and native transport fields against the bound on the earlier development cohorts wherever those records are available.
4. Save proposed and returned arrays before scoring. Use independent integrals and assess maximum and initial errors, optional recovery, elapsed time, cost of checking, false accepts and the maximum empirical gap to the estimate. Require every returned field to satisfy both limits. Withhold an accuracy claim if an observed error exceeds the estimate by more than 1e-10. No bound on a different physical problem follows.
5. Allocate 40 CPU minutes and 192 MiB for this supplement within the existing task budget. Use a separate verification run of the original 21,450 calls to check that the new API leaves the earlier comparisons unchanged.
