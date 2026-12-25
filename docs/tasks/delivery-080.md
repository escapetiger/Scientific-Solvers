# Repository and private delivery handoff

On 21 December 2026 the owner authorized committing and pushing the toolbox to the existing public repository and requested that the eventual delivery include training data and models. Codex is the sole writer and delegated technical reviewer. Keep the Git history and the private artifacts separately recoverable. Preserve the existing numerical evidence, working model library and user runs. No change to distribution rights, client acceptance or the [formal test conditions](../project/test-schedule-v2.md) is implied.

## Public code

Commit `e449c334d20f3ad6e21bd48657c6fd088a70a354` preserves the reviewed [accuracy snapshot](accuracy.md). The 650 submitted files matched the review manifests. A clean copy passed 1,246 tests. The first [hosted check](https://github.com/escapetiger/Scientific-Solvers/actions/runs/50726436276) stopped at mypy 2.5.0 because the default initial value of Python's sum could give the graph norm an integer result.

The follow-up initializes the sum of squares with the first spatial derivative. Every supported mesh has at least one axis. A dense reference checks both orientations for continuous and discontinuous elements in one through three dimensions. In 48 local comparisons the edge indices and weights were byte-identical to the original implementation. The derivative matrices were unchanged. These comparisons covered both mesh families, full and absent periodicity and polynomial degrees one and two.

Run `python -B -m pytest -q tests/test_mesh.py tests/test_balance.py` for the targeted checks. All 111 passed locally. The full verification procedure is in [the workflow](../../.github/workflows/ci.yml). Keep the original commit for replay of source-bound experiments.

The [next hosted run](https://github.com/escapetiger/Scientific-Solvers/actions/runs/50727124924) passed type checking and exposed a timing assumption in the cancellation test. Both results were already available at the first nonempty poll. The extracted wheel passed all 1,252 tests locally. The revised test runs both solvers and holds the DG result in the child process until the HTTP cancellation. No production scheduling or tolerances changed. The cancellation, recovery and shared-input tests passed on one, two and three CPUs with `python -B -m pytest -q tests/test_workbench.py -k 'combined_neural_and_fem_settings or method_threads_share_one_query or group_cancel_and_recover'`.

The [third hosted run](https://github.com/escapetiger/Scientific-Solvers/actions/runs/50727812731) passed cancellation but reported a final Radau IIA wave slope of 4.57 at an absolute error of 6.45e-12. For the first discrete mode the scalar stability function predicts a truncation error near 5e-12. The revised test keeps the 16-to-32-step rate check and checks absolute error below 1e-11 at 64 steps. It also checks both fifth-order slopes on the second mode, where the 64-step error is above 4e-10. Across 12 choices of eigenvector sign, matrix triangle and LAPACK driver per space, the second-mode slopes ranged from 4.9869 to 4.9950. All 61 tests passed with `python -B -m pytest -q tests/test_fem_collocation.py`. The time integration code is unchanged.

## Private materials

- Keep all 85 prepared field models paired with their 755 training blocks, original generator, seeds, preset mapping and file digests. The 41,536 pairs use `scientific-solvers/cg-block/1` from 0.3.0.dev0. Use a fresh cache for [the current generator](../../scripts/prepare_models.py). Do not rename or relabel old blocks as version 2.
- All original training inputs and the first reference trajectory per block were regenerated and matched exactly. The field models also completed 1,108 checks across both mesh types using [the verifier](../../scripts/verify_operators.py). Those comparisons use local numerical references.
- Keep the three selected [response models](../response.md), the training and validation rows with split identities, candidate fits, calibration records, policy and the replay source together. Keep the [historical study](../delivery/restoration.md) and its original verification utility intact.
- Local reproduction matched all 36 candidate weights and all three selections. The [advection comparisons](../../research/accuracy/README.md) include 12 training runs on two distinct sets of 32 training and eight validation trajectories. Their checkpoints, optimizer states, input digests and validation keys were checked against the saved runs. Keep these controls separate from the prepared library.
- Preserve the generated local supervision and weights for the default two-node element, two line laws, rectangular patch and perforated plate. Both line networks, the patch and the ring reproduced the [NOEM experiments](../reports/noem.md) with the original weight digests. The default element matched a separate fit from its saved arrays.
- Preserve the development fields and decisions separately from training. The [analysis](../../research/response/summarize.py) checked 21,450 recorded calls and regenerated five CSV tables and the JSON summary byte for byte. The calls include deliberately unsuccessful interventions.
- Verify the private package offline with a separately retained SHA256 digest, a clean extraction, model and data checks, retraining and a Git restore. Record the final revision, artifact digests, exact commands and observed results alongside the local archive. Exclude private user trials, client documents and reserved final labels. Any off-host transfer requires an authorized destination and scope.

## Local cleanup on 25 December 2026

Codex removed superseded builds, test checkouts, generated staging data, installer caches and unreferenced logs. Historical task notes describe the files present at review time. Use the retained 0.8.0.dev0 handoff for recovery, including the original 0.3.0.dev0 training generator. Keep the four elapsed-time inputs used by `research/response/summarize.py` and the complete restored study checked by the [historical verifier](../delivery/restoration.md). For the archived dependency notice check, recover the package metadata and licenses from the retained Conda archives in a temporary directory. Search both the `info` and `pkg` streams of each `.conda` file.

All 894 protected files, including the ten handoff files, live models, training blocks and private runs, matched their pre-cleanup digests. The historical verifier checked 100,869 restored members and 177 additional files. The experiment manifests matched commit `e449c334` and the retained private inputs. Replaying the analysis matched 21,450 calls, five CSV tables and the JSON summary. The workspace check covered 375 presets, 85 model configurations and 22 queries. Codex reviewed the cleanup against the inventory and the working tree. Product tests passed 1,254 cases and the development tools passed 15.

Run these checks from the checkout with the existing Python environment. Set `OUT` to an existing scratch directory with no `tables` subdirectory.

```sh
set -eu
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m pytest -q -p no:cacheprovider
python -B -m unittest discover -s tools -v
python -B scripts/check_workspaces.py --models .local/scientific-solvers/models
python -B research/response/review.py .local/accuracy-05 .local/accuracy-03
python -B research/response/summarize.py .local/accuracy-05 "$OUT/tables"
for file in cells.csv references.csv spectra.csv stages.csv times.csv results.json; do
    cmp "$OUT/tables/$file" "research/response/$file"
done
(cd .local/delivery-0.8.0.dev0 && sha256sum --strict --check SHA256SUMS)
```
