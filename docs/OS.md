# Scientific Solvers development OS

Use the repository-local `tools/ss-os` command with Python 3.14 and a full Git checkout for the [historical study](STATUS.md). The [current toolbox](../README.md) has its own [engineering handoff](tasks/README.md).

The original submission chain ends at event 145 in commit `6714fa890f4155ee7f06198ca721a00a4b18d903`. For those specific accepted submissions, the [source reader](../tools/ss_os/study.py) hashes displaced source, tests, scripts, examples and guides directly from a local Git archive. It requires the exact original journal prefix and does not execute, restore or import historical code. The live plan, task read sets, receipts, journal, interfaces and undisturbed files still undergo the original integrity checks. Reopened and new submissions bind current files. A clean historical check does not validate the current product. A shallow checkout missing the study commit cannot verify this history.

## Start a session

Codex selects and accepts internal work under the [owner's 2026-12-14 delegation](development/workflow.md#codex-delegation). Earlier references to individual owner acceptance describe the prior workflow. Resume the active card, then follow the queue without a confirmation step between tasks. The CLI records work performed by Codex during a session. It does not launch a background agent.

```sh
git status --short
tools/ss-os validate
tools/ss-os next
tools/ss-os context build S01
tools/ss-os context blockers S01
```

Replace S01 with the assigned card. Read its brief, the [context map](README.md) and [current status](STATUS.md). Check unfinished processes before resuming. `next` shows any task holding the writer slot first. Otherwise it ranks actionable repairs before new tasks, then prefers the longest remaining dependency chain. A blocked task releases the slot. Its descendants must wait. A recommendation conveys no authority to spend, train, change an environment, disclose material or accept a result.

| Local source | Purpose |
|---|---|
| [research/plan.toml](../research/plan.toml) | Task graph, output requirements, check IDs in list order, read sets, budgets, interfaces and stage membership |
| `research/runs/NNNNNN.json` | Ordered, hash-linked events. An empty history means all packages are unstarted. |
| `research/evidence/SNN/` | New sanitized result and review files for each attempt. Keep superseded evidence. |
| `research/interfaces/SNN.json` | Manifest paths used to compute shared artifact digests |
| [Task cards](tasks/solo-work.md) and [status](STATUS.md) | Generated views. Use `tools/ss-os status --write` after plan edits or an interrupted refresh. |
| [Coverage matrix](project/requirements.md) | Human review of client requirements, delivery contents and cross-package semantics |

Only the plan and the journal drive progress. Keep each event with its referenced files. Do not edit the generated pages, event sequence or hashes to force a pass. Evidence and reports must be suitable for the repository. Keep client files, private models, weights, raw fields, test labels, tokens and machine-specific exports outside these records. Refer to sanitized manifests by digest.

## Work on one task

1. After assignment, record the writer, resource budget and exact files in scope. List every changed deliverable and test with repeated `--output` flags. Add `--input` for other code, configuration or manifests that can affect the result. Read-set files are included automatically. Paths are relative regular files. Avoid hidden directories, generated OS files and symbolic links. Outputs may be created after start. Scope is a declaration the reviewer must compare with the actual diff.
2. Use `--authority` with a dated reference for S10 generation, S11 training, S25 written test conditions and final access, and S29 reconstruction. If prerequisites are missing, record a blocker. Actual authorizations still apply to every task.
3. Derive tests independently of the implementation. Keep query-time data separate from offline labels. Preserve failures, cancellation, wall-clock costs, and negative scientific findings. Record one claim per check or explicitly name all checks that a single result demonstrates.
4. Save the pre-check digest with `begin`. Run the check separately, write a sanitized report and record it immediately. Any change to the task, declared files, read set, interfaces or accepted upstream records requires a fresh check. The tool records the operator's statement about the run. The reviewer must inspect the result.
5. Submit only after every check is supported. Review the exact subject and record the internal decision. Reopen stale packages upstream first and re-run affected checks. Earlier experiments never become new evidence solely by importing a plan.

### Example workflow

The following example illustrates S01. Use actual paths and observations for the active card.

```sh
tools/ss-os start S01 --by codex --budget "2 developer days, no compute jobs" \
  --output docs/project/decision-log.md --output docs/project/test-conditions.md
tools/ss-os note S01 --reason "Record the current revision, unresolved issues and next check here"
# After producing the output, before the actual checks
before=$(tools/ss-os begin S01)
# Complete and save the review of C1–C3 before recording it
tools/ss-os evidence S01 --begin "$before" --check C1 --check C2 --check C3 \
  --command "$actual_command" --result "$observed_result" --exit-code "$actual_exit" \
  --file research/evidence/S01/check-01.md --claim "$bounded_observation"
tools/ss-os submit S01
tools/ss-os context build S01
```

Use a fresh nonempty evidence file for every event. Include the revision, dirty state, method, runtime, commands, actual exit codes, measured results, negative cases, limitations and next action. For manual checks describe the procedure and use a recorded checklist with zero only for a completed successful check. `PASS` requires exit code zero. `FAIL`, `SKIPPED` and `NOT RUN` keep the named check and command unresolved until a successful rerun of that pair. Omit the exit code for `NOT RUN`. The most recent result for each check must be current. A failed accuracy target belongs in the scientific report even when the evaluation procedure passed.

### Review, return and acceptance

`submit` emits a subject digest of current inputs and evidence. Save a separate review report with the exact `Subject: <digest>` line, findings for every check, limitations, and a final `Verdict: accept` line only for a successful review. Use the same writer identity for a separate self-review pass. A different name records a separate reviewer. The tool cannot authenticate people, signatures or approvals.

```sh
# After a successful review of this exact subject
tools/ss-os accept S01 --subject "$reviewed_subject" --by codex \
  --review research/evidence/S01/review-01.md --delegated
tools/ss-os validate
tools/ss-os next
```

The delegated flag records the standing authority and requires reviewer `codex`. An explicit decision can still be recorded with `--approval` instead. Neither flag fills in a review or satisfies a separate task authority. A successful acceptance prints eligible work. Continue with the first actionable card immediately. If a review fails, use `return`, fix the issue and repeat the checks. If only a specific external prerequisite is absent, use `block` on the affected task and continue independent work.

| Transition | Command | Effect |
|---|---|---|
| Not started or Blocked → In progress | `start S01 ...` | Check parents and reserve the single writer slot. A restart needs a new scope record and checks. |
| In progress → Ready for review | `submit S01` | Bind the subject and keep the writer slot reserved. |
| Ready for review → In progress | `return S01 --reason "..."` | Retain history and require fresh evidence. |
| Ready for review → Done | `accept S01 ...` | Recheck the subject, review file and internal decision authority. |
| Pending work → Blocked | `block S01 --reason "..."` | Preserve attempts and release the slot. Resume with `start`. |
| Done → Not started | `reopen S01 --reason "..."` | Withdraw current credit. Dependants need fresh evidence after reacceptance. |

Every modifying command publishes a new numbered event without overwriting an existing event, then refreshes both generated views. If interrupted, inspect `history` before repeating any action. Recover a published event with `status --write`. Restore missing or altered historical records from verified backups. The hash chain detects accidental edits and gaps. It provides no protection against a party rewriting the history or removing its tail.

## Compatibility and gates

For each task with interface keys in its brief, create `research/interfaces/SNN.json` before `begin`. Use a JSON object with exactly those keys, each mapped to an actual repository-relative sanitized manifest file. For example, S05 could publish `{"poisson_reference":"research/contracts/poisson-v1.json"}`. Declare that file as an output on S05. S08 and S10 declare the files they actually consume as inputs. The tool computes SHA-256 over manifest bytes at both ends. The reviewer checks that those manifests identify the actual data, models and settings used.

`tools/ss-os overlap` checks all nine groups. Pass a key to inspect one. Missing evidence is pending. A mismatched digest blocks verification. Equality checks identity only. Validate units, split integrity, calibration and timing boundaries with the [compatibility checks](project/requirements.md#compatibility-checks-across-packages).

| Command | Cumulative evidence | Meaning |
|---|---|---|
| `tools/ss-os cover G1` | S01–S16 | Stage 1 internal package |
| `tools/ss-os cover G2` | S01–S24 | Stage 2 internal package |
| `tools/ss-os cover G3` | S01–S32 | Final internal package |

Only verified tasks count. A stale input, result or review withdraws credit through the dependency graph. Each gate checks the endpoints through that stage. Later consumers are checked at their own stage. The last gate still requires human checks of the agreed environment, witness, rights, actual payload and client disposition. No gate authorizes release.

The [status page](STATUS.md) credits whole accepted task estimates. The longest dependency chain is a lower bound for parallel work. Use total remaining days for solo planning. Use `note` to record time spent, outstanding effort, machine hours, unavoidable delays and the weekly finish forecast. Follow the [early completion plan](project/roadmap.md#earliest-completion-path).

## Maintenance

`tools/ss-os validate` verifies the versioned plan, journal integrity, current seals, historical evidence hashes and generated views. It can pass with zero research tasks completed. Exit 0 means the requested check succeeded, 1 means an overlap or gate is pending or inconsistent and 2 means invalid input, stale state or a refused action. The [command registry](COMMANDS.md) lists the separate OS regression tests. Run numerical checks independently for scientific changes.

Use [pilot evidence](reports/pilot-baseline.md) only within its original scope. Keep changes to agreed scope and durable decisions subject to the [workflow](development/workflow.md).
