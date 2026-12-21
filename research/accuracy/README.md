# Accuracy experiment, 18 December 2026

Codex predeclared a local development comparison on the dirty main checkout at
6714fa8. Use one CPU, one thread, no installations, no official fields, no
publication, at most 40 minutes and 4 GiB working memory. Stop for unexpected
exceptions or overlap. Use the archived study solver and verified existing
weights, keeping the original study immutable. See docs/project/benchmark-cards.md.
Generate 64 independent cases in each of 12 populations with key accuracy-20261218.
Compare neural, original hybrid and a conservative hybrid with Poisson residual
and transport trajectory acceptance capped at 0.01. Keep heat unchanged.
No fitting on evaluation cases. Count every scheduled case. Require successful
execution and physical relative L2 at most 5% ID and 10% OOD before rounding,
maximum over positive checkpoints. Inspect direct accepts and wall cost.
A separate current product experiment may use up to 6000 training updates on
generated advection data and three seeds, same error targets on the product
metric. No claims of formal test release or unchanged protocols.

After observing the interpolation error, spend the remaining 960 updates on
64 intervals, 80 epochs, training seeds 1702 through 1704, new data seed 812.
Use the same shifts, sample counts and time grid. Require all individual
physical trajectory peaks to pass. Retain the seed 1702 plan by convention.

## Findings and scope

The historical comparison uses the [three cards](../../docs/project/benchmark-cards.md)
at revision 6714fa8. Each of the 768 new physical groups is checked against the
original allocation, sample pool, integration and rehearsal identities. The sampler
uses the original range names with a new draw key, without reading any reserved
field. The solver receives only physical parameters. The evaluator integrates
continuous errors after execution using degrees 8 and 12. The largest relative
difference was below 3e-15. The threshold cap is on a diagnostic, not an error bound.
The independent study variant retains the trained weights and original calibration
as a ceiling. It does not modify the historical policy or product defaults.

| Family | Original hybrid ID peak | Capped ID peak | Capped parameter OOD | Condition OOD | Geometry OOD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Poisson | 3.083% | 0.963% | 0.300% | 0.227% | 0.303% |
| Heat | 0.229% | 0.229% | 0.398% | 0.158% | 0.242% |
| Transport | 3.547% | 0.716% | 0.503% | 0.878% | 0.411% |

Each hybrid passed 768/768 with zero fallback. Standalone neural passed 604/768.
Corrections rose from 578 to 616. Transport ID median query time went from
29.17 to 30.32 ms. See [all cells](results.json) for the other timings. These are
single calls per route with alternating order on a shared i7-11800H CPU, excluding
model loading and scoring. No speed claim. Raw private JSONL SHA256
29b0abf2f1f721db2dc9af0a286ef123ec1229775cbbd6c55e328f8e4a185815.

### Current product, 0.7.0.dev2

At fixed speed the periodic translation map is linear. A Fourier layer can
learn mode-dependent phase shifts with a simultaneous time readout. We used
width 16, radius 15 and a linear activation. The original mixed plan remains
available. We varied both spectral coverage and architecture. The longer mixed
control checks whether extra epochs alone suffice.

| Plan | Intervals | Epochs | Data seed | Peak ID | Peak OOD |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mixed | 32 | 60 | 811 | 19.034% | 35.949% |
| Mixed, longer | 32 | 180 | 811 | 8.077% | 25.866% |
| [Linear Fourier](../../examples/operator-advection-linear.json) | 32 | 180 | 811 | 4.807% | 4.801% |
| [Linear Fourier, fine](../../examples/operator-advection-fine.json) | 64 | 80 | 812 | 1.138% | 1.192% |

Each plan used 32 training inputs and 8 validation inputs for checkpoint selection.
For each data seed the three training seeds saw the same 32 ID and 32 development
OOD inputs (amplitude times 1.6). Both linear plans passed every case for all
three seeds. Entries take the maximum over seeds, inputs and times 0.1 through
0.5 in increments of 0.1. The first three rows are paired. The last row changes
grid, training length and cohort together. It is a fresh development check.
See [paired records](advection.jsonl) and [fine records](fine.jsonl).

The workspace compares P1 nodal fields. The additional physical check translates
the given initial P1 function continuously at unit speed, splits intervals at
both sets of knots and integrates squared differences by two-point Gauss quadrature.
It checks initial values against saved inputs. This avoids hiding interpolation
error. The experiment covers fixed-speed periodic advection, not a velocity shift
or general PDEBench performance. The study's P0 transport and this P1 example
are separate problems. No formal acceptance or generalization guarantee follows.

## Reproduction and handoff

From a clean private output location in the existing scientific-solvers environment
with the three original local S11 checkpoints and matching contracts available,
run from the repository root. Preserve previous outputs. The two Python source
paths below must stay separate.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir .local/accuracy-01 .local/accuracy-02
git archive 6714fa8 src/scientific_solvers | tar -x -C .local/accuracy-01
PYTHONPATH=.local/accuracy-01/src timeout 2400 python -B research/accuracy/compare.py > .local/accuracy-01/rows.jsonl
python -B research/accuracy/summarize.py > research/accuracy/results.json
export PYTHONPATH=src
timeout 900 python -B research/accuracy/advection.py > .local/accuracy-01/training.jsonl
python -B research/accuracy/physical.py > research/accuracy/advection.jsonl
timeout 600 python -B research/accuracy/advection.py --fine > .local/accuracy-02/training.jsonl
python -B research/accuracy/physical.py --fine > research/accuracy/fine.jsonl
python -B research/accuracy/check.py
python -B -m pytest -q tests/test_operator_data.py tests/test_operator_lab.py
ruff check research/accuracy
python -B scripts/check_context.py
git diff --check
```

The 12 fits used 6,000 updates. Private run IDs and wall times vary.
The retained fine trial bb2141cfba0b9335526ba9078bd4ba77 uses epoch 80.
Its weights-80.npz SHA256 is e89a8b8c2e42a5671d93d0a32104b7ed5a19adeb7a5ab19964f3822c97d3f854.
The model is stored locally under .local/accuracy-02/models/.operators/runs/.
The live library was left unchanged.

Codex reviewed the development artifacts separately on 18 December. The checks
reproduced the aggregates from saved records, rejected missing, duplicate and
misgraded observations, mismatched initial values and an incorrect model fingerprint,
and verified import into a temporary library. All 119 targeted product tests passed.
Internal acceptance covers only these development experiments. Next evaluate
the retained model on a new set of initial spectra at fixed speed, without
changing the checkpoint. S25 still needs written conditions and access authority.
