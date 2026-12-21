# Local restoration and replay guide

**Status • private development only.** This guide covers the independent three-equation study. It does not release the reserved test fields. The [study protocol](../development/rehearsal-protocol.md) specifies the frozen methods, budgets, error metric and retry rules. Read the [review checklist](review.md) before considering any external use.

## Contents and runtime

The archive has one inventory, six deliverable categories and a separate standard-library reader. The categories share a normal project layout so relative links, imports, example commands and hashes still work. `INVENTORY.json` records each member, size, category, SHA256 and origin relative to the base revision. It distinguishes modified and new working files. The archive is private and unencrypted. Keep it on controlled local storage. Neither a hash nor an operating-system file mode establishes authorship or distribution permission.

| Category | Main items |
|---|---|
| A | `wheel/` contains the pure Python wheel and build record. Source, tests, solver examples and development utilities remain in their normal locations. |
| B | `.local/s11-{family}-01/` contains the selected model, optimizer state, configuration, criterion, validation history, example and cost records. `scripts/stage1_trial.py` and `scripts/stage1_train.py` support training and reload. |
| C | `.local/s10-01/` contains the authorized training, validation and calibration groups. The [allocation](../project/sampling-plan.md), definitions and generators document the remainder. The original completion record binds the prior full allocation. All 768 reserved fields and their role directories are absent from this kit. |
| D | `docs/`, `environments/`, `third_party/` and the development records supply instructions, prior evidence, component identities, available notices and open issues. |
| E | The [first](../reports/interim-1.md) and [second](../reports/interim-2.md) interim reports have independent evidence inventories in `research/contracts/`. |
| F | `docs/reports/final-research.md`, the matching PDF, an offline result explorer and `research/rehearsal/results/` accompany `.local/study-main-01/`. The latter contains the sealed development run, original fields, failures, observations and analysis. |

Use an existing, authorized Linux x86-64 CPU prefix with CPython 3.14, one real float64 PETSc rank, DOLFINx, PyTorch, NumPy, MPI and the [documented runtime](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/runtime-checklist.md). The replay launcher also needs `taskset`, Bubblewrap and functioning user namespaces. Keep the operating system allocator, firewall and installed environment unchanged. The parent verifier imports NumPy for measurement. The test section needs pytest. Figure regeneration additionally needs Matplotlib. The HTML result explorer has no network or package dependency.

The [native artifact list](../../environments/conda-linux-64-explicit.txt) and [CPU supplement](../../environments/reconstruction-cpu-pip.txt) describe the earlier isolated reconstruction on this machine. Review native origins, runtime libraries and the supplementary wheel digests first. The kit contains no dependency installation files. For an authorized new environment follow [change control](../development/environment.md) and the [reconstruction evidence](../development/reconstruction.md). The development and CPU builds of PyTorch differ. A successful same-host CPU replay cannot qualify another machine.

## 1. Check the recipient copy

Use the separately trusted SHA256 values for the archive and verification script from the release inventory. Compare those values before running even the reader. A damaged or untrusted copy must be quarantined. Supply the actual filenames and independent values in the current shell. Use a fresh direct path for the restored copy. Do not follow symlinks.

```sh
umask 077
printf '%s  %s\n' "$READER_SHA256" unpack_kit.py | sha256sum --check
printf '%s  %s\n' "$KIT_SHA256" scientific-solvers-private.zip | sha256sum --check
python -I -S -B unpack_kit.py scientific-solvers-private.zip \
    --sha256 "$KIT_SHA256" --restore solver-replay
python -I -S -B unpack_kit.py scientific-solvers-private.zip \
    --sha256 "$KIT_SHA256" --restore solver-replay --check-tree
cd solver-replay
python -B tools/ss-os validate
python -B scripts/check_context.py
PYTHONPATH=tools python -S -B -m study.review
```

The restore check compares every member, file mode and directory. It reconstructs an empty worker directory only from a matching receipt with no returned measurements. It rejects unrelated files and directories. Run it before generating additional outputs. Preserve a verified read-only master separately if another verification is needed. The development OS checks internal history and prerequisites. The [evidence review](development-review.md) links the 12 requirements to current artifacts and checks the public-facing tables against their development receipts. Formal G3 remains open.

## 2. Verify software and use the toolbox

For all following commands start in the restored project root. Set `CPU_PREFIX` to an absolute, previously approved prefix on the replay host. The following defaults use the interpreter already on the path and one available logical CPU. Record the actual target and digest separately. The command verifies the recorded freeze against a constant before using any weights.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CPU_PREFIX="$(python -I -B -c 'import sys; print(sys.prefix)')"
CPU="$(python -I -B -c 'import os; print(min(os.sched_getaffinity(0)))')"
FREEZE=9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
WHEEL=wheel/scientific_solvers-0.1.0.dev0-py3-none-any.whl
printf '%s  %s\n' "$FREEZE" .local/study-main-01/freeze.json | sha256sum --check
python -B -m study.replay study-main-01 study-origin-01 \
    --digest "$FREEZE" --wheel "$WHEEL" --prefix "$CPU_PREFIX" --cpu "$CPU" --section origin
```

The launcher validates wheel member names, every RECORD hash, package metadata and the 36 module bytes. It extracts the wheel to its own private directory. Both the import probe and solver jobs use that copy under `/package`. The external prefix is mounted read-only. This workflow needs no package installation. Where a separate installation has been authorized, inspect the wheel and dependency declarations first. In that dedicated environment use `python -m pip install --no-index "$WHEEL"`, run `python -m pip check` and verify the imported package location from outside the checkout with `python -I -B -c 'import scientific_solvers as s; print(s.__version__, s.__file__)'`. This optional installation is distinct from the tested extraction procedure.

The [toolbox guide](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/toolbox.md) gives parameter maps, checkpoint conventions and lower-level interfaces. The following source examples perform no reference lookup. Use trusted weights only. These JSON summaries contain execution and runtime validation. An independent reference measurement is needed for accuracy.

```sh
for family in poisson heat transport; do
    python -B examples/solve.py "$family" classical
    for route in neural corrected hybrid; do
        python -B examples/solve.py "$family" "$route" \
            --weights ".local/s11-$family-01/selected.pt"
    done
done
```

### Inspect the archived results offline

Open `docs/reports/study-explorer.html` in a browser to read the population-level tables and paired comparisons. Open `.local/study-main-01/fields/index.html` for the private field demonstration. Select an equation, population, case, route and time. Move the probe to compare the represented solution and analytic value. Toggle signed error and zoom to inspect individual cell averages or a cross section through the triangles. The full-query decision sequence stays fixed as you change the displayed time. The intervention table is separate.

The field view uses the first case in each planned stratum and the largest measured neural and hybrid errors in each population. Ties follow assignment order. These examples illustrate numerical behaviour and cannot estimate population rates. The raw first warm values are embedded as binary64 data in the HTML. Keep this standalone file under the same controls as the study directory. Both pages work offline and require local JavaScript. No Python process or server is needed to view them.

## 3. Reproduce the development evidence

Use an unused identifier for each output directory. The default checks the core and numerical tests, twelve public examples, a separate recovery demonstration, reference regeneration, checkpoint reload and one group per comparison cell with all forced interventions. Add `--full` as shown to regenerate all 672 permitted fields and account for all 6,180 scheduled units in isolated batches. Replay each returned primary once. An original missing primary is recorded as SKIPPED and kept out of the replay batches. The [incident record](../../research/rehearsal/README.md#14-december-2026-utc--dispatch-interruption) preserves the observations available before each interruption. No held-out query or reference directory is mounted. A replay verifies numeric reproducibility without duplicating cold starts or replacing original measurements.

```sh
python -B -m study.replay study-main-01 study-replay-01 \
    --digest "$FREEZE" --wheel "$WHEEL" --prefix "$CPU_PREFIX" --cpu "$CPU" --full
python -B -m study.reconcile study-main-01 study-replay-01 --digest "$FREEZE"
```

For targeted checks add one `--section` from `tests`, `examples`, `demo`, `references` or `matrix`, always with a fresh output name. The reference stage loads the role-specific inputs, verifies the training-only normalization, validation criterion, source and model hashes, regenerates fields without the stored labels and then compares them offline. The model check restores the selected state and optimizer in a namespace with no data mount. The matrix worker sees a restricted runtime and physical requests only. Keep `replay.json`, individual stage files, the compressed outputs and `differences.jsonl`. A process error leaves the evidence prefix in place. Investigate it before any further check.

Match execution, actions, validation, mesh and checkpoint times exactly. Require field differences at most 1e-10 + 1e-8 times the original magnitude, and primary error differences at most 1e-8. Saved training examples use 1e-12 absolute tolerance. Never use a tolerance to forgive a changed decision. Identify all changed statuses and missing fields. Compare timing distributions separately. The [independent checker](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/tools/study/audit.py) recomputes the original errors using analytic moments.

The [reconciliation step](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/tools/study/reconcile.py) requires a full replay. It reads the ordered differences and compares the cell counts, mean, median, 95th percentile and maximum error with the original summary. Keep `reconciliation.json` alongside the stage records. A successful check can include genuine misses of the proposed accuracy limits. A skipped case can appear only with a matching interruption receipt. The two missing ablation results cannot be recovered from another timing repetition.

To regenerate summary tables from the original observations, preserve the original assessment. This example creates a separate assessment, audit and export in the private study directory. Check package versions if reanalysis produces different values. Assessment timestamps change the digest of each new summary.

```sh
python -B -m study.evaluate study-main-01 --digest "$FREEZE" --output repeat-01
python -B -m study.statistics study-main-01 --digest "$FREEZE" --input repeat-01
python -B -m study.audit study-main-01 --digest "$FREEZE" --input repeat-01
python -B -m study.export study-main-01 --digest "$FREEZE" --input repeat-01 --output preview-repeat-01
```

Use the [study record](../../research/rehearsal/README.md) for the original experiment commands. The historical exclusion source files and the original computation environment remain with the originating workspace. A new measurement campaign requires its own independent preflight and identifiers. The restored copy supports checking the sealed development run without access to any historical or client labels.

## 4. Record the result

Use the [review record](review.md) for the host, actual commands, operator, discrepancies, evidence digests, witness and receipt. Preserve outcomes even when invalid or inconclusive. Keep internal replay, target qualification, client participation, transfer and acceptance as separate records. This guide grants no release or service cleanup authority.
