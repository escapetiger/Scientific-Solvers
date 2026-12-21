# Input-based resolution for periodic P1 transport

Additional development test, declared by Codex on 21 December 2026 after the fixed-grid comparison. Keep the primary learned transport checkpoint and the same continuous translation metric. Do not query a reference or solve at test resolutions before deciding a grid.

## Resolution rule

Let $v_j$ be the periodic nodal coefficients on $N$ equal intervals, excluding the repeated endpoint. On the unit interval the input norm squared is $E=\operatorname{mean}(2v_j^2+v_jv_{j+1})/3$. Let $d_j=v_{j-1}-2v_j+v_{j+1}$ and $J^2=\operatorname{mean}(d_j^2)/E$. Relative errors are unchanged on a period of length $L$. Reject a physical norm $\sqrt{LE}\le10^{-12}$ for relative planning.

For each positive integer refinement $q$, the output mesh has $M=qN$ intervals. A translated input is linear except for one slope jump of size $N d_j$ per translated input knot on the unit interval. Each output interval contains at most one such interior knot. For a kink at relative position $\alpha$, interpolation has a tent error of height $|N d_j| \alpha(1-\alpha)/M$. Integrate the square and sum the intervals. With $\alpha(1-\alpha)\le1/4$, the relative interpolation error is at most $J/\sqrt{48q^3}$. The exact orthogonal projection has no larger error.

The input P1 Fourier coefficient at $k\ne0$ equals $-N^2\widehat{d}_{k\bmod N}/(2\pi k)^2$ by two integrations by parts with derivative jumps. Use the forward transform divided by $N$. The product readout retains $|k|<4M$. Group the harmonics into blocks of $N$, include both signs and use Parseval. The omitted squared relative norm is bounded by

$$\frac{J^2}{8\pi^4}\left(B^{-4}+\frac1{3B^3}\right), \qquad B=4q.$$

The series estimate uses the first term plus the tail integral. The omitted modes are orthogonal to the retained ones. Projection is contractive, and the difference between projected and exact output is orthogonal to the projection residual. Add the squared mesh bound, squared tail bound and squared uniform complex gain error, then take the square root. Use the [model-specific response estimate](analysis.md) for all signed cycles. This is a conditional real-arithmetic planning bound, not a measured validation result. The input spacings and output size matter. No shift, future values, or development label is needed.

## Additional checks

Retain the first two 256-profile P1 cohorts. Use criterion 0.05 on the first band and 0.10 on the others, with a second run using the stricter 0.05 everywhere. Add a new 256-profile cohort with seed 20261223, all four bands at 0.05. Add 64 independent full-spectrum inputs from seed 20261224 (64 normal nodal samples, repeated endpoint), both signs of velocity, periods 1 and 1.5, 64 intervals and 0.05. Include alternating signs exactly at Nyquist. Check the worst over all five post-initial times against the reported bound and the limit. No adjustment of weights or criteria. At most eightfold refinement. Record every failure and the number of output intervals. Keep this challenge separate from the 512-cell P0 benchmark.
