# Command registry

Run from the repository root. Commands below either exist in this package or are explicitly marked unestablished. A listed command is not a claim that it has run on the owner's machine.

## Development OS

From the repository root, use the existing Python 3.14 interpreter. The [operating guide](OS.md) lists lifecycle flags, side effects, evidence requirements and exit codes.

| Purpose | Command | Effect |
|---|---|---|
| Validate the S series | `tools/ss-os validate` | Read-only graph, journal, evidence and generated view checks |
| Inspect eligible work | `tools/ss-os next` | Read-only priority order |
| Accept an internally reviewed task | `tools/ss-os accept S01 --subject "$reviewed_subject" --review "$review_file" --by codex --delegated` | Substitute the current card and exact reviewed submission. Record the [delegated decision](development/workflow.md#codex-delegation) and print next work. |
| Inspect a task | `tools/ss-os context build S01` | Read-only brief with reference digests |
| Inspect blockers | `tools/ss-os context blockers S01` | Read-only explanation |
| Inspect history | `tools/ss-os history S01` | Read-only event history |
| Inspect progress | `tools/ss-os status` | Read-only dashboard |
| Update generated documentation | `tools/ss-os status --write` | Rebuilds docs/STATUS.md and docs/tasks/solo-work.md |
| Check an internal stage | `tools/ss-os cover G1` | Exit 1 while incomplete. Also supports G2 and G3. |
| Check shared identities | `tools/ss-os overlap` | Exit 1 for pending or mismatching interfaces |
| Exercise OS fixtures | `python3 -B -m unittest discover -s tools -v` | Temporary test workspaces only |
| Format check | `ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py` | Tooling outside package defaults |
| Lint | `ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py` | Tooling outside package defaults |
| Type check | `python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py` | Separate tooling type check |

## Workspace and environment

Use `git status --short` before editing. Run `conda activate scientific-solvers` in a Conda-enabled shell. No installation or environment change is required. Check `git check-ignore .local/check` before storing private artifacts. For an authorized environment capture use a new directory with `python scripts/capture_environment.py --output ".local/environment-snapshots/baseline-$(date -u +%Y%m%dT%H%M%SZ)-$$"`. Raw exports must remain private.

## Project checks

| Purpose | Command | Scope |
|---|---|---|
| Documentation | `python3 -B scripts/check_context.py` | Read-only links, routing and generated task structure |
| Whitespace | `git diff --check` | Tracked edits |
| Formatting and lint | `ruff format --check .` and `ruff check .` | Package, tests, examples and configuration |
| Types | `python -m mypy` | Strict configured package checks |
| Core | `python -m pytest -q -p no:cacheprovider` | Source tree, optional integrations deselected |
| Installed package | `python -m pytest -o pythonpath=` | Requires an installed project wheel in an authorized environment |
| Numerical integration | `python -m pytest -q -p no:cacheprovider -m 'integration and numerical'` | Serial DOLFINx, PETSc and optional neural integration. Report device skips. |
| Poisson regression | `python -m pytest -m 'integration and numerical' tests/test_poisson_fenicsx.py -s` | Continuous-reference refinement and failure checks |

## Examples and bounded experiments

Run from the root with assertions enabled. Use a fresh destination for every write. Select only the commands within the assigned task and authorized compute budget. Native checks can populate JIT caches.

| Purpose | Command | Scope |
|---|---|---|
| Poisson convergence | `PYTHONPATH=src python examples/poisson.py` | Four grids, JSON on stdout |
| Independent Poisson verification | `python scripts/validate_fenicsx.py --output .local/poisson-NEW.json` | Creates a report |
| Two producers | `PYTHONPATH=src python examples/poisson_records.py --output-dir .local/records-NEW` | Writes fields and strict run records |
| Parameterized reference checks | `PYTHONPATH=src python scripts/t004_final_numerics.py poisson` | Also accepts `heat` or `transport`. Bounded diagnostics only. |
| Heat refinement | `python scripts/t004_heat_refinement.py` | Space and time checks with fixed-mesh limitations |
| Transient partition study | `PYTHONPATH=src python scripts/partition_study.py --output .local/partition-NEW` | Development coupling diagnostics |
| Dataset generation | `PYTHONPATH=src python scripts/t004_generate_dataset.py --output .local/data-NEW` | Nine development views by default. `--train-only` selects three. `--exercise-failure` tests recovery. |
| DeepONet workflow | `PYTHONPATH=src python scripts/t005_deeponet.py --help` | Inspect `prepare`, `train` and `infer` separately. Training requires authorization. |
| Hybrid example | `PYTHONPATH=src python examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion examples/poisson_criterion.json --output .local/hybrid-NEW` | Requires the matching private checkpoint and sidecar |

## Reproduction

The [accepted Poisson run](reports/2026-12-08-acceptance.md) records exact inputs and checks. The [CPU replay](development/reconstruction.md) requires retained private inputs and an existing authorized prefix. Use a new destination and explicit task authority for training replay.

```sh
cpu_prefix="$PWD/.local/t008-reconstruction-01/env"
PATH="$cpu_prefix/bin:$PATH" CONDA_PREFIX="$cpu_prefix" "$cpu_prefix/bin/python" -I -B scripts/replay_poisson_training.py --output .local/training-replay-NEW
python3 -B scripts/reconstruction_notices.py .local/t008-reconstruction-01
```

Record actual results, skipped checks and limits in SS-OS. Update this registry when commands change.
