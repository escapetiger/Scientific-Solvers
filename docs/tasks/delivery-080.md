# Repository and private delivery handoff

On 21 December 2026 the owner authorized committing and pushing the toolbox to the existing public repository and requested that the eventual delivery include training data and models. Codex is the sole writer and delegated technical reviewer. Keep the Git history and the private artifacts separately recoverable. Preserve the existing numerical evidence, working model library and user runs. No change to distribution rights, client acceptance or the [formal test conditions](../project/test-schedule-v2.md) is implied.

## Public code

Commit `e449c334d20f3ad6e21bd48657c6fd088a70a354` preserves the reviewed [accuracy snapshot](accuracy.md). The 650 submitted files matched the review manifests. A clean copy passed 1,246 tests. The first [hosted check](https://github.com/escapetiger/Scientific-Solvers/actions/runs/50726436276) stopped at mypy 2.5.0 because the default initial value of Python's sum could give the graph norm an integer result.

The follow-up initializes the sum of squares with the first spatial derivative. Every supported mesh has at least one axis. A dense reference checks both orientations for continuous and discontinuous elements in one through three dimensions. In 48 local comparisons the edge indices and weights were byte-identical to the original implementation. The derivative matrices were unchanged. These comparisons covered both mesh families, full and absent periodicity and polynomial degrees one and two.

Run `python -B -m pytest -q tests/test_mesh.py tests/test_balance.py` for the targeted checks. All 111 passed locally. The full verification procedure is in [the workflow](../../.github/workflows/ci.yml). Keep the original commit for replay of source-bound experiments.

## Private materials

- Keep all 85 prepared field models paired with their 755 training blocks, original generator, seeds, preset mapping and file digests. The 41,536 pairs use `scientific-solvers/cg-block/1` from 0.3.0.dev0. Use a fresh cache for [the current generator](../../scripts/prepare_models.py). Do not rename or relabel old blocks as version 2.
- All original training inputs and the first reference trajectory per block were regenerated and matched exactly. The field models also completed 1,108 checks across both mesh types using [the verifier](../../scripts/verify_operators.py). Those comparisons use local numerical references.
- Keep the three selected [response models](../response.md), the training and validation rows with split identities, candidate fits, calibration records, policy and the replay source together. Keep the [historical study](../delivery/restoration.md) and its original verification utility intact.
- Verify the private package offline with a separately retained SHA256 digest, a clean extraction, model and data checks, retraining and a Git restore. Record the final revision, artifact digests, exact commands and observed results alongside the local archive. Exclude private user trials, client documents and reserved final labels. Any off-host transfer requires an authorized destination and scope.
