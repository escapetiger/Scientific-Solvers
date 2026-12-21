# Proposed Stage 1 allocation and cost limits

S09 · 14 December 2026 · Metadata design for R02, R05, R06 and R10. The [S08 pilot](../../research/evidence/S08/check-01.md) measured one physical query per family. It cannot estimate a failure distribution. The following limits are internal planning choices under the [delegation](../development/workflow.md#codex-delegation). The [client conditions](test-conditions.md) remain open.

## Independent cases

| Family | Train | Validation | Calibration | ID | Parameter OOD | Condition OOD | Geometry OOD | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Poisson | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 480 |
| Heat | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 480 |
| Transport | 128 | 32 | 64 | 64 | 64 | 64 | 64 | 480 |

The [metadata sampler](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/src/scientific_solvers/splits.py) uses a separate stage1-design-v1 namespace, seed 20261214 and independent SHA-256 draws keyed by family, role, index and parameter. Draw on the [declared domains](benchmark-cards.md) at millionth precision with rejection to avoid modulo bias. Balance transport signs within roles and Poisson parameter tails within that shift. Verify the ordered membership digest before generation. The original development sampler and its catalog remain unchanged.

Reject any duplicate physical group or overlap with the entire v1 roster and other known pilot parameters. The S09 audit records the historical inputs. Use only the approved membership digests from that audit for the next stage. Entire trajectories, refinements, patches and retries inherit the same role. Training alone fits preprocessing, validation selects weights and separate calibration fits indicators. Segregate final references from development and runtime. Membership hashes alone provide no access isolation.

**Precision.** With 64 independent cases the two-sided 95% Wilson half-width at a 50% proportion is about 11.9 percentage points. At 32 per sign it is 16.4 points. With zero failures the one-sided 95% binomial upper limit $1-0.05^{1/n}$ is 4.57% for 64 and 8.94% for 32 under a common independent risk model. Report balanced subgroups separately where risk varies. For false acceptance among accepted queries use the actual accepted count. A zero denominator is undefined. These sizes support descriptive comparisons. They cannot certify rare failures or a guarantee on unseen OOD populations. A 64-case calibration set has rank resolution 1/65. Timing repetitions do not change these counts.

## Reference qualification

Admit a field only after successful finite execution, structural and quadrature checks, complete required times, and continuous relative error at most 0.005 ID or 0.01 OOD. For heat and transport use the maximum over positive observation times and record the initial projection. Reject unverified metrics. Retain every attempt and cost. Never replace a failed group by an easier one. Predeclare allowed resolution retries before any solve. At exhaustion keep the deficiency, stop affected generation and investigate on independent development data.

- Poisson starts at 64 subdivisions per axis. The S05 checks support that resolution on the measured cases. No automatic refinement beyond 64.
- Heat starts at 32 subdivisions and 128 steps. A separate bounded reference check may qualify a 512-step retry on the same group under the S06 limits. No retry after non-finite data or a broken contract.
- Transport at 512 cells failed the pilot ID gate at 0.63345%. Keep the upwind method as a comparison route. Before producing labels, separately verify exact translated cell averages and their P0 reconstruction against the continuous analytic solution. Record the new reference identity before use. The pilot failure remains in the ledger.

For the transport proposal, orthogonality on a uniform periodic grid of $N=512$ cells gives the squared relative projection error

$$
\frac{\sum_{m=1}^3 a_m^2(1-\operatorname{sinc}^2(m\pi/N))}{\sum_{m=1}^3 a_m^2},
\qquad (a_1,a_2,a_3)=(A,A\beta,\gamma),\quad \operatorname{sinc}(z)=\sin(z)/z.
$$

Translation preserves the mode energies. Physical length cancels in the ratio. From $\sin z\geq z-z^3/6$ on these positive arguments, $1-\operatorname{sinc}^2 z\leq z^2/3$. The amplitude-weighted mean of $m^2$ is at most $20/17$ when $\gamma=0$, and at most 5 when $0\leq\gamma/A\leq1$. This gives relative bounds 0.003843 and 0.007922 respectively. Validate the implementation independently, including exact cell integrals, signed translation, the additive third mode, period changes and physical quadrature. This bound applies only to projection of the analytic solution.

## Budget and stop conditions

The one-shot external measurements included a forced heat failure and its retry, as well as a rejected transport case. Applying 2.77, 2.54 and 0.20 seconds and 650258, 417054 and 311727 stored bytes per case to 480 cases each gives 2644.8 serial seconds and 661938720 bytes. A sensitivity case with 25% additional full attempts in each family gives 3306 seconds and 827423400 bytes before backups. This is a cost scenario. The implementation and retry mix will change. No throughput guarantee follows from one cold process.

Propose at most two hours of serial local generation and 4 GiB total including working copies and one backup. Re-estimate after the first eight authorized cases per family. Stop on a projected overrun or a quality or access breach. Close the transport qualification gap and verify a separated final store before full generation. No production run is started by S09.

For S11 propose one CPU float64 baseline per family, seed 20261215, a fixed maximum of 2000 updates, validation every 100 updates and at step zero, and selection by validation only. Start with one measured development minibatch before committing a full trial. Limit each trial to 30 minutes and 2 GiB peak process memory. Allow 1 GiB retained model artifacts across the three trials. Record failures and stop at limits. The three-step Poisson trial missed its development target. Its 21.57 seconds include initialization and four separate reloads and cannot be scaled linearly to a training forecast.
