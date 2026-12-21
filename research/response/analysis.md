# Error accounting for the learned response

This is an offline calculation for the smooth [benchmark cards](../../docs/project/benchmark-cards.md). It addresses the **direct** learned operator in real arithmetic with the saved dyadic weights. The measured complete hybrid, including the partition exchange, energy filter, discrete evolution, corrective solves, failures and floating-point arithmetic, requires its own observations. No calibrated score is an upper bound.

## Physical input and training

The network learns a scalar or complex response shared across spatial frequencies. The design uses [Fourier space parameterization](https://arxiv.org/abs/2010.08895) and [time composition](https://arxiv.org/abs/2302.03358) as starting points. The constant-coefficient PDEs make a scalar response practical. We fix slopes and centers from a seed, solve the linear least squares problem for the readout and retain the least width meeting the predeclared validation goal. For each family the predictor has the form

$$G(x)=w_0+\sum_{j=1}^d w_j\tanh(s_j(x-b_j)),\qquad 0\le x\le 1.$$

A complex output uses two real readouts. Training fields give output/input modal quotients. The rectangle trainer samples the physical forcing or initial temperature and the corresponding solutions, then applies the orthonormal type-I sine transform. The periodic trainer integrates over cells and takes a discrete Fourier transform. Only harmonics actually excited in the training field enter the fit. There are no training examples for the third transport mode. Heat and transport use only short-step targets. A long step uses a composition of the learned short propagator. Operator fitting and choosing a width use disjoint ID groups. Separate calibration is performed after selection.

The runtime implementation consumes forcing, initial conditions, prescribed boundary data and geometry. For Poisson the factors $\lambda_m$ in the source are part of the specified input. For transport the code uses the cell averages **at zero time**. No division by the exact PDE symbol to solve Poisson, analytic heat decay or characteristic translation at prediction time supplies a learned output. Sine and cosine functions of spatial coordinates implement the basis. Full-grid transforms and restricted strip synthesis are checked against each other.

## Scalar bounds from defects

For Poisson write $z=\kappa\lambda=2^j(1+x)$ using the binary exponent. The gain is $2^{-j}G(x)$. Its relative scalar error is the absolute residual $R=(1+x)G(x)-1$. Use the largest upper bound on $|R|$ over all subintervals.

For heat write $z=\kappa\lambda t$ and $n=\max(1,\lceil 2z\rceil)$. One step uses $x=2z/n$ and $H(x)=1+xG(x)/2$. The defect $R=H'+H/2$ bounds the absolute local error by $\int_0^1|R(s)|\,ds$ through variation of constants. Clipping the output to the contractive range $[0,1]$ cannot increase this error. The telescoping error of $n$ factors is at most $n$ times the local bound. The card parameters imply $z\le\pi^2/4<2.5$, hence $n\le5$. Multiplying by $5\cdot13$ bounds the relative gain error because $e^{2.5}<13$.

For transport let $z=mct/L$ be the signed number of cycles. Subtract an integer number of turns, use conjugation for the negative direction and split magnitudes above $1/4$ into two equal parts. One step of magnitude $x/4$ turns has raw response $H(x)=1+xG(x)/4$ with complex defect $R=H'+i\pi H/2$. Again the integrated defect bounds the local absolute error. The exact solution has unit modulus. If the integral bound is $\eta<1$, the prediction cannot vanish and projecting to the unit circle adds at most $\eta$. Squaring a unit complex number amplifies the difference by at most two. The worst gain error is at most $4\eta$. The same result applies at the half-turn tie and to either direction.

## Reproducible interval arithmetic

[envelope.py](envelope.py) treats each float in the checkpoint as its exact rational value. It uses no test queries, numerical reference field or diagnostic cutoff.

1. For a hidden input $y$, bound $e^{2|y|}$ by summing its positive series through order 40. Bound the remainder by twice the 41st term since subsequent ratios are below one half. Round the argument, terms, sums and the increasing map $(E-1)/(E+1)$ outwards on a $10^{-26}$ lattice, applying sign last. The code checks $|y|\le 5/2$ and a maximum interval width of $10^{-18}$. Bound $\pi$ with the alternating arctan series using $\pi=16\arctan(1/5)-4\arctan(1/239)$.
2. At every mesh point use a rational within the tanh interval. With $|s|\le2.5$ the errors in $T=\tanh(s(x-b))$, $s(1-T^2)$ and $-2s^2T(1-T^2)$ are at most $1,5,25$ times the interval width. The last inequality uses $|1-3T^2|\le2$. The checked sum of absolute readout weights is at most $10^5$, so the vector 1-norm errors in $G,G',G''$ are at most $10^{-13},5\cdot10^{-13},2.5\cdot10^{-12}$. With $|G|\le10^5$, $|G'|\le2.5\cdot10^5$, the checked $\pi$ uncertainty below $10^{-20}$ adds less than $10^{-14}$ in the defects and first derivatives. Substitution in the above formulas gives less than $10^{-10}$ in each of $R$ and $R'$. Add this allowance at each endpoint.
3. The $j$th derivative of tanh is a polynomial of degree at most $j+1$ in tanh. Differentiating and multiplying by $1-T^2$ bounds its coefficient 1-norm by $2^j j!$ by induction. Thus $B_j=2^j j!\sum_i\|w_i\|_1|s_i|^j$ bounds $\|G^{(j)}\|_1$ for $j>0$. Use $2B_4+4B_3$ for the fourth derivative of the Poisson residual. For a time step, $D_j=(B_j+j B_{j-1})/2$ bounds derivatives of orders $j=4,5$. Use $D_5+2D_4$ for the defect.
4. Subdivide $[0,1]$ into 1,024 equal intervals of length $h$. Cubic Hermite interpolation gives an upper bound on each interval of the largest endpoint value norm plus $h/4$ times the largest endpoint slope norm plus $h^4\sup\|R^{(4)}\|/384$. Indeed the two value weights are nonnegative and sum to one. The two absolute slope weights sum to $hs(1-s)\le h/4$ in the unit coordinate $s$. The remainder follows by applying Rolle's theorem four times to the interpolation error minus a multiple of $(x-a)^2(x-b)^2$ that makes it zero at the point of interest. For a vector, use a real linear functional of dual norm one attaining the norm at that point. Take the maximum across intervals for Poisson, or the sum times $h$ for the integral bounds. All arithmetic after the rational enclosures is exact. Report decimals rounded up.

## Spatial representation

These bounds assume the card's smooth spectra. Write $\delta$ for the relative gain bound, which equals the absolute one for unit-modulus transport.

**P0 on the periodic line.** The exact projection loses the squared norm fraction $1-\operatorname{sinc}^2(m\pi/N)\le (m\pi/N)^2/3$ per mode, with $\operatorname{sinc}(x)=\sin(x)/x$. Orthogonality gives a weighted mean of $m^2$ bounded by $20/17$ for two modes and by 5 when the third amplitude is at most $A$. The projected modes are orthogonal as well. The contraction of the exact projection gives a total bound of the square root of the weighted projection fraction plus $\delta$ at $N=512$.

**P1 on rectangles.** Map $x=L\xi$ to the unit square. Both norms acquire the same factor $\sqrt L$. For a plane wave with phase $\theta$ linear in the coordinates and barycentric coordinates $l_i$, Taylor expansion at the evaluation point gives a pointwise interpolation error at most
$$\tfrac12\sum_{i<j} l_i l_j(\theta_i-\theta_j)^2.$$
The linear terms cancel, and the sum is the weighted phase variance before the factor $1/2$. On one triangle the averages of $l_i^2 l_j^2$ and $l_i^2l_jl_k$ with distinct indices are $1/90$ and $1/180$. With $a,b,c$ the three squared phase differences in units of $(\pi/N)^2$, the mean squared error is bounded by
$$\frac{(\pi/N)^4}{360}V(a,b,c),\qquad V=a^2+b^2+c^2+ab+bc+ca.$$
Each sine product $\phi_m$ is a sum of four plane waves with frequencies $(\pm m,\pm 1)\pi$. On the uniform mesh with a common diagonal, the interpolation errors of those four waves are orthogonal after summing identical triangles translated across the grid. Distinct signs give a geometric sum of roots of unity with nonzero frequency modulo $N=32$. The diagonal contributions use $m+1$ twice and $m-1$ twice, interchanged if the diagonal is reversed. The relative bound for this mode is therefore
$$e_m=(\pi/N)^2 \sqrt{\frac{V(m^2,1,(m-1)^2)+V(m^2,1,(m+1)^2)}{720}}.$$
Orthogonality of the two continuous sine modes bounds their combined relative gain error by $\delta$. Their coefficient magnitudes satisfy $|a_2/a_1|\le1/4$ even after heat decay. The nonnegative trace and nonnegative first amplitude give $\|u\|\ge\sqrt L\,a_1/2$. The triangle inequality gives total relative error at most $\delta+(1+\delta)(e_1+e_2/4)$.

## Applicability

The spectral estimates apply to the supplied three families and the stated time and parameter ranges with their prescribed representations. Arbitrary high-frequency profiles, nonlinear coefficients, discontinuities, different boundary types and the fixed-speed P1 stress experiment have different errors. Even a small modal error can coexist with large error between grid points. The calculation does not bound new datasets, finite-precision implementations or the consequences of failed corrections.
