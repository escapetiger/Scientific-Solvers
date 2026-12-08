# T008: Scientific comparison, reproduction and delivery

- Progress: Blocked
- Requirement IDs: R01–R12
- Entry: preceding requirements have linked evidence; final protocol frozen

## Goal / read set
Deliver the methods, artifacts and reproducible conclusions. Read [requirements](../project/requirements.md), [scope](../project/scope-and-deliverables.md), [evidence](../context/experiments-and-evidence.md), [workflow](../development/workflow.md), approved specifications and actual task evidence.

## Experiments
Run classical-only, neural-only, neural plus adaptation/correction, and the full hybrid policy on equivalent tasks and predefined quality targets. Account for tuning a credible classical baseline, warm/cold state, hardware, synchronization and transfer boundaries. Report paired samples, repeats, variability/intervals, failures, timeouts and ablations; do not selectively drop poor cases.

Separate data generation, training/tuning, load/compile, inference, diagnostics, adaptation, correction, fallback and total latency. Plot amortized lifecycle cost as a function of query count with assumptions; no finite break-even claim when hybrid online cost is not lower. Model/environment differences and task coverage must be disclosed.

Final ID/OOD tests remain untouched until the protocol freezes. Findings that inspire a new method require a new protocol/test arrangement, not retuning while calling the original test held out. Link tables/figures to scripts and raw recorded results.

## Reproduction and release
Reconstruct in an authorized clean environment and replay representative core/FEM/neural/hybrid workflows. Audit package/data/model provenance and distribution permissions. Hash and inventory source/config, weights, data/generators, technical/user documentation, examples and English report. Explicitly state unsupported platforms, MPI/GPU modes and unmet targets.

Owner authorization is required before public repository changes, package publication or artifact uploads. Finish a backup/restore exercise for irreplaceable artifacts. Do not include secrets, raw private URLs or local prefixes in delivery.

## Acceptance
Every requirement links to real evidence or an explicitly accepted limitation; clean reproduction succeeds on the declared platform; deliverables load and run from documented steps; no unsupported accuracy/speed claims; final owner/client review recorded as applicable.

## Stop
Unreproducible headline results, missing licenses/provenance, final-test leakage, hidden failed cases, or unapproved publication. An honest negative result is preferable to a fabricated successful benchmark.

## Evidence and handoff

### External handoff review on 2026-12-09

**Disposition: retain the accepted local delivery. External transfer remains
Blocked.** The December 9 delegation covers research, acceptance and commits.
The reviewed materials identify no external recipient and grant covering the
requested artifacts and permitted use. A recipient-specific agreement could
supply this evidence. The source register describes a research task and records
the signature status of the supplied terms as unverified.
[Source register](../references/sources.md) · [Scope](../project/scope-and-deliverables.md)

| Artifact examined | New evidence |
|---|---|
| Backup04 source/evidence archive at `06e912a` | Its SHA256 matched the detached receipt. All 114 members carrying file data decoded as UTF-8. None matched a whole-file digest in the reconstruction comparison below. |
| Reconstructed project wheel, SHA256 `371ac855c8252954be8770b8177461a8f9b09feda008cd27aa48febd2d98e7d6` | Its 16 package modules were byte-identical to all 16 archived modules. The only other entries were `METADATA`, `RECORD` and `WHEEL`. The metadata declared three dependencies for the `dev` extra and supplied no project license field or license file. |
| Private backup02 | Verified the archive hash and the selected checkpoint and development catalog against both the backup inventory and the live files. The catalog's 39 artifact hashes matched. Its 12 qualified Poisson solves supplied eight training and four validation instances. The training plan matched the catalog, membership and parent-checkpoint hashes. This establishes which inputs produced the selected weights. |

The comparison used 84,417 hardlink and 3,014 symlink digest entries from the
425 reviewed Conda packages and calculated SHA256 over 13,183 file members of
the seven hash-verified supplementary wheels. The sole matching project file
was the four-line Hatchling `WHEEL` header, identical to eight dependency
entries. Neither transfer candidate contains the scientific dependency binaries.
This check detects identical complete files. It cannot establish the origin of
individual lines or ownership of the source, report, data or weights.
[Archive receipt](../delivery/verification-2026-12-08.json)

The seven reachable local commits yielded no project license or transfer grant
in the reviewed history. The configured remote reported `main` at `ba39981`,
`licenseInfo: null`, and zero issue or pull-request records. The remote
observation applies to that commit. GitHub's license detection has limited
coverage, and a wheel's license-expression field describes that particular
distribution archive. The repository history, artifact metadata and delegated
research authorization were evaluated separately.
[GitHub license detection](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository) · [Python core metadata](https://packaging.python.org/en/latest/specifications/core-metadata/#license-expression)

Read-only checks ran from `25bf4a0`:

```sh
git log --all --format='%h %s'
git ls-tree -r --name-only 06e912a
git ls-remote --symref origin HEAD
gh repo view escapetiger/Scientific-Solvers --json licenseInfo,defaultBranchRef --jq '{licenseInfo,defaultBranch:.defaultBranchRef.name}'
gh api --method GET 'repos/escapetiger/Scientific-Solvers/issues?state=all&per_page=100' --paginate --jq 'length'
python3 -B .local/t008-rights-2026-12-09/check_payload.py
```

The private check script has SHA256
`b2864c1f7887657eba91c53ee4393171c3de13547162822c5c90050c3e87cbe3`.
Its output in `.local/t008-rights-2026-12-09/payload-result.json` has SHA256
`62754c93d693d73703ee374eaece3d8f0e3afd30c9653f46dc183b316418bff2`.
A second run produced byte-identical output. `python3 -B scripts/check_context.py`
passed (47 Markdown files, 188 local links, nine task cards), and
`git diff --check` passed. Numerical tests were NOT RUN in this documentation review.
Reopen the transfer review when there is evidence covering an actual recipient,
the named artifacts and their intended use. Scientific acceptance remains as
recorded on December 8.

### Delegated acceptance on 2026-12-08

Local scientific comparison, same-host CPU reproduction and private source/evidence
delivery are accepted with the limits in the [review](../reports/2026-12-08-acceptance.md).
The owner delegated this decision and the local commits. Each of the 126 frozen
fields was reassessed. The full hybrid corrected the two failing neural cases and
met the seven declared targets at higher median latency than classical FEM.
The review covers the 425 native packages and seven wheels used for reconstruction.
External delivery remains **Blocked** under the rights/provenance stop condition.
The repository lacks evidence of the rights to transfer the project source,
data and weights. The package metadata inventory cannot establish those rights.
If external delivery is pursued, its recipient, artifact list, applicable grants
and notices need to be established for that specific transfer. Scientific and
limitation acceptance are complete. Earlier gate descriptions below are historical.


Status: Blocked at rights/final-review and explicit-limitation acceptance gates;
the authorized isolated Linux CPU reconstruction now passes. Not Done. No accepted limitation
or owner/client review is invented. Base main ba39981a7b1670abb5b742af7b6b07194c3e9286;
current source is dirty and uncommitted, with existing user work preserved.

| Acceptance criterion | Result/evidence |
|---|---|
| Requirements link to evidence or accepted limitations | PARTIAL: research report maps R01–R12; T005 5% development target remains unmet; broader population/three-PDE neural and risk claims lack owner acceptance |
| Clean reproduction succeeds | PASS for declared serial Linux x86_64 CPU scope: new425-artifact Conda prefix, reviewed hash-pinned pip supplement, rebuilt installed wheel,126 core/31 numerical tests pass; one CUDA-only skip; exact neural/hybrid/Poisson replay. See reconstruction continuation below |
| Deliverables load/run documented steps | Bounded source/native/CPU/CUDA/checkpoint/hybrid evidence passes; delivery inventory/backup/replay record appended below |
| No unsupported accuracy/speed claims | PASS: all errors/failures and role sizes disclosed; hybrid slower, no finite break-even under stated scenario |
| Final owner/client review | NOT RUN; required by task acceptance, cannot be self-approved |

The protocol froze model/criterion, exact seven fresh final-role IDs, methods,
repeats and quality targets before label generation; T004 catalog ID overlap audit
passed. Four final-ID and one of each separate OOD group, 3 repeats, six methods
(four required plus two Schwarz ablations) produced 126 runs. No model/policy
tuning followed reference release. Dataset schema/split semantics are unchanged;
eight existing train labels reused in each <=12-view catalog, only seven new final
labels generated, all qualified at unchanged admission gates. No full pool.

```sh
(set -C; /usr/bin/time -f 'wall_seconds=%e max_rss_kib=%M' timeout --signal=KILL 60s env PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/autonomous_pipeline.py compare --output .local/t008-comparison-01 > .local/t008-comparison-01.stdout.txt 2> .local/t008-comparison-01.time.txt)
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg python scripts/delivery_evidence.py summaries --output .local/t008-delivery-01
```

Both exit 0. Comparison 22.24 s / 990456 KiB; protocol SHA256
488f6a216ac2576495454328196a09d7cfd5e409ea9ce82f8141135cbc678c0f.
Full hybrid worst relative error .02369609, zero observed false accepts, two
corrections/seven queries, no nominal fallback. Neural fails one ID and geometry
OOD case. Classical/correction/Schwarz worst .00300539. Median online times incl
native assembly: classical26.45 ms, neural16.92 ms (provided query geometry),
correction57.30 ms, full hybrid62.55 ms. Slow repeats retained; timings are not
controlled hardware-tuned/cold-vs-warm benchmarks. No speedup claim.

Scientific report: docs/reports/t005-t008-research.md. Role-stratified CSV/JSON,
raw actions/fields/assessments/access audits and lifecycle figure/scenario are
private. Linear lifecycle assumes measured small-case medians and selected-lineage
fixed costs39.19984 s; hybrid slope exceeds classical, so no finite break-even.
This calculation is not measured large-pool throughput or total project cost.

Archive replay requires honest non-Git provenance: dataset.local_provenance now
records UNVERSIONED_SOURCE_ARCHIVE/dirty=True when Git is absent, preserving the
same schema and normal behavior inside Git. A new core regression covers this.
No dataset artifact, membership, normalization or accepted protocol is changed.

External blockers: clean scientific reconstruction needs a separately authorized
isolated environment/install plan; missing project license/IP/data/model rights
and final owner/client review require owner decisions. No public release, remote
CI, MPI/GPU FEM, CUDA training or generalization certificate is authorized or
claimed. Next safe owner action is review of this concrete delivery and decision
on reconstruction/rights and disposition of unmet targets; no further final-label
retuning. All source work/checks feasible under current constraints continues
through the backup/replay record below before handoff.


A concrete read-only reconstruction preflight ran (exit0):

```sh
(set -C; timeout --signal=KILL 30s conda create --prefix .local/t008-clean-env-01 --file environments/conda-linux-64-explicit.txt --offline --dry-run --json > .local/t008-clean-plan-01/conda-dry-run.json 2> .local/t008-clean-plan-01/conda-dry-run.stderr.txt)
python -m pip cache list hatchling
python -m pip cache list torch
```

The dry-run created no prefix and emitted empty stdout/stderr despite --json;
it does not establish dependency feasibility. Public explicit snapshot has425
Conda artifacts, no Torch; active Torch's installer is pip. No locally built
Torch/Hatchling wheels are reported. No conclusion about all HTTP caches or remote
availability is inferred. Exact pip wheel origins/offline inputs remain unverified;
assessment.json retains the limits. This is a concrete incomplete reconstruction
plan, not a passing scientific environment replay or a reason to alter the working
baseline. Separately approved clean-prefix/install assets/plan are needed under
ADR-0002 before real dependency operations. No environment was created or changed.

### Completed private delivery and restored-source replay

```sh
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/delivery_evidence.py backup --output .local/t008-backup-02
PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 python scripts/delivery_evidence.py replay --output .local/t008-backup-02
```

Both exit0. Exclusive archive source-model-data.tar.gz:679 files,10078110 bytes,
SHA256 777b3b32d24ac4a1f3db32f228820afe8cff76e1e6a4b307aa8041eba751a41b.
All restored bytes match inventory.json; restore-verification.json is PASS.
replay-verification.json records six actual exit0 commands:126 core tests (1.55s),
32 numerical tests (10.42s, no skips), independent checkpoint inference (max
difference0), hybrid example (SUCCESS/PASS/UNVERIFIED), context, and isolated
restored-source import/no ancestor-Git provenance. Replay uses the installed
scientific environment; clean dependency reconstruction is still NOT RUN.
Earlier backup01 remains untouched, including its pre-timing-fix source snapshot.
Backup02 contains validated current source/model/data and documentation at capture;
this post-execution result and handoff are later documentation-only additions.
No raw private environment snapshots or Git objects are in the delivery archive.
Archive and model/data remain ignored/private; no upload or publication occurred.

The late CPU Execution timer fix includes preprocessing in its stated scope.
Historical comparison outer timers were already inclusive; historical artifacts
remain unchanged. Current-tree checks:126 core/32 numerical pass, Ruff formatting
and lint pass, mypy33 files pass, context and whitespace pass. Exact final commands
and protected-file integrity checks are in the execution plan.

Final status remains Blocked. Required owner inputs: a reviewed/authorized isolated
scientific reconstruction plan with reproducible pip/native assets; license/IP/data
and model distribution disposition; review of the unmet neural target and bounded
coverage limitations; final scientific/delivery acceptance. No further training or
policy tuning may reuse released final labels. No running experiment remains.

### Authorized clean reconstruction completed (2026-10-22)

The owner's follow-up explicitly authorized a new isolated environment and reviewed
installation. This supersedes the earlier reconstruction authorization blocker;
all earlier failed/not-run entries remain historical evidence. The pre-installation
plan, exact version/source constraints, command recipes, timings and failures are
in [the reconstruction record](../development/reconstruction.md). Private immutable
logs and command vectors are in `.local/t008-reconstruction-01/`.

The broad declaration and425-artifact explicit snapshot omit pip Torch and some
runtime/build helpers. Added only a new hash-pinned optional CPU pip supplement;
original environment declarations/snapshots remain unchanged. Exact native builds
were fetched/verified,425-link/zero-unlink transaction reviewed, then installed by
copy in the new prefix. Torch2.14.1+cpu replaces no existing scientific package in
that prefix; it intentionally differs from the original2.14.1+cu132 build.
Runtime helper versions match the original environment. `pip check` passes.

| Actual check | Outcome |
|---|---|
| Native artifact fetch/transaction verification | PASS;135.14s; all425 versions/builds/MD5s, no unlinks, new prefix only |
| Native installation | exit0;88.73s; peak386388KiB |
| Pip reviewed download/install | exit0;3.98s/16.78s; install peak160156KiB; initial network/metadata preflight20.49s separately |
| Wheel rebuild/install | exit0;.77s/.92s; all16 package Python files equal captured source |
| Installed-wheel core tests | exit0;126 passed/32 deselected;2.40s test/2.83s process |
| Numerical integration tests | exit0;31 passed/1 CUDA-only skipped/126 deselected;19.16s test/20.70s process; peak685308KiB |
| Fresh neural inference | exit0;3.28s; nodal difference0 at tolerance1e-12; canonical field hash equal |
| Frozen query-only hybrid | exit0;5.34s; PREDICT/ACCEPT and SUCCESS/PASS/UNVERIFIED unchanged; nodal difference0 at tolerance1e-10 |
| Four-grid Poisson example | exit0;2.53s; errors/rates exactly equal prior record, positive KSP reasons, boundary gate and[1.7,2.3] gate pass |
| Preservation | PASS;1793 protected environment metadata files,11 original declaration/snapshot files, both prior backups unchanged |

New wheel SHA256:
371ac855c8252954be8770b8177461a8f9b09feda008cd27aa48febd2d98e7d6.
Production source is unchanged. One installed-wheel test harness assumed a src-only
layout and exposed optional backends through site-packages; fixed that test only.
First core run125pass/1fail, static-ldd audit failure and omitted checkpoint-sidecar
copy failure are retained and diagnosed in the record. No numerical criterion was
weakened. Installed modules and actual native mappings originate in the new prefix;
copied src was outside test import paths and JIT caches were private.

Reconstruction acceptance is now PASS for this same-host serial real-float64 CPU
platform. DOLFINx import also maps host libcudart13.3.29; whether it is optional on
a CUDA-free machine is untested. Host runtime hashes/import sequence are recorded;
the test establishes no GPU computation or CUDA-free portability. It does not
establish GPU reconstruction, another architecture/OS,
multi-rank MPI, remote CI, population model quality or speedup. No labels were
used to tune a model/criterion; no calibration/final/OOD label catalog was copied.
T008 remains Blocked only for final owner review, rights/provenance disposition
and acceptance of the documented unmet/bounded scientific targets. Neither owner
acceptance nor rights approval is invented. No commit/push/publication occurred.

### Refreshed source/evidence delivery selection

The current [delivery inventory](../delivery/README.md) replaces backup02 as the
active source/evidence selection. Backup ID is t008-source-evidence-2026-10-22-03,
new destination .local/t008-backup-03. It includes the current reconstruction
guide, CPU pip supplement, corrected installed-wheel isolation test, all current
source/config/specifications/report and explicitly reviewed aggregate/test evidence.
Private datasets, weights, experiments, environments/snapshots and old archives are
excluded; all original evidence remains in place. This is not a model/data release.

Completeness depends on the independent PASS receipt at
docs/delivery/verification.json matching the exact inventory/archive hashes, not
on this selection statement. The receipt is detached to avoid self-referential
hashes; source/docs are frozen before capture. Refer to it for actual counts,
hashes, removed/superseded entry totals, restoration and checks executed. Existing
backups remain valid historical records, not the current release inventory.
T008 remains Blocked at owner decisions and final acceptance. Inventory review
does not select a license, grant rights or authorize publication.
