# Accuracy of the three parameterized families

On 21 December 2026 in Asia/Shanghai the owner requested continued algorithm research until the project error targets are met. Codex is the sole writer and delegated technical reviewer. Base `6714fa890f4155ee7f06198ca721a00a4b18d903` on main with 437 outstanding changed paths, including the [previous experiment](../../research/accuracy/README.md). Preserve these files, the live model library, the historical study and all sealed fields. This is separate product research. S25 is blocked on written test conditions and final access authority.

## Development plan

- [Protocol](../../research/response/plan.md). Check the retained field model on different spectra, then address extrapolation in the three families. Implement reusable learned responses in the current package with an independent way to fit, save, reload and use them. Investigate representation error separately.
- Exercise the complete partitioned hybrid on independent development cases. Compare all four routes, the previous learned operator, and component ablations. Inspect mistakes, corrections, false acceptance, stress paths and cost. Keep query inputs isolated from scoring. Recheck all groups after a change with a new independent draw key.
- Review public code, physical metrics, digests, result completeness and reproduction separately. Preserve unsuccessful trials. Add developer commands and bounded usage guidance.

## Budget

Use the existing local CPU environment, one thread per trial, up to 2 GiB RSS per numerical worker, 4 GiB total new working storage and 6 CPU hours for development experiments. Reserve a further 3 CPU hours for verification and replay. No dependency changes, remote transfers, production samples, user model replacement, external submission, Git commit or publication. Stop affected work at limits, on split collision, unaccounted outputs, non-finite numerics or unexpected exceptions. Investigate and record a new attempt after a correction. For each predeclared run count failed and missing cases. Work on unrelated checks independently.

## Portable verification

Exercise the frozen native finite element and learned routes in the local kit on the exact hashed development inputs already used in the numerical reference experiment. Include an optional independent offline check of each frame using the product environment alone. Compare all 3,852 pairs to the saved historical quadrature scores, tracking missing cases, altered inputs and differences above 1e-10. Reuse the prescribed training and selection rule. No new choices or populations. Allow up to 12 CPU minutes and 32 MiB for this verification within the allocated replay budget.

Also audit the conditional transport estimate on 1,024 generated, exactly band-limited Fourier polynomials with nonzero mean, signed motion, odd and even grids, random errors and biased or reversed output. Include the initial time. Use 16-point Gauss integration per cell as a separate check. Tolerate at most 1e-10 underestimation. This probes an assumption of the policy, independent of system attainment. Limit this audit to two CPU minutes and 1 MiB of retained outputs.

## Handoff on 21 December 2026

**Done for internal development.** Codex implemented [ADR-0013](../architecture/decisions/ADR-0013-spectral-responses.md) and accepted the exact subject in a [separate review](../../research/response/review.md). See the [API guide](../response.md), [main result](../../research/response/README.md), [cell data](../../research/response/cells.csv) and [operating limits](../../research/response/guard.md). There was no Git commit, push, remote execution, dependency change, replacement of saved models or restart of the existing workbench. Ten of the 593 prior live files changed intentionally. All other prior files retained their hashes. The 57 additions include the handoff and review. The tree now has 494 outstanding paths with all untracked files expanded.

- The new standalone prediction, corrected prediction and complete partitioned hybrid each passed 1,536/1,536 matched inputs. The earlier standalone control passed 1,233. Each of the 12 complete-hybrid cells passed 64/64 twice. ID and shifted maxima were 0.3836% and 0.7675%. The complete hybrid also passed 1,836/1,836 separate stress points with peak 0.8241%. No inaccurate final acceptance occurred. The previous complete hybrid had also passed a different development draw.
- The independent product FEM and learned methods each passed all 3,852 tighter reference checks. Direct comparison of 24,840 frames gave a maximum difference of 8.30e-15 or less. All 1,920 original perturbations passed the project targets. The optional checked transport policy passed 1,536 repeated trials on 256 inputs with 512 DG recoveries. It needs a declared band limit. Separate experiments on adaptive output size and 20,480 frames of random band-limited data are documented in the report.
- The full hybrid's warm median exceeded the earlier classical control in 11 of 12 cells. The host had less than the proposed 16 GiB available to Linux. Other checks sometimes ran on other logical CPUs. These are development observations. Dedicated cold timing, other PDEBench equations, external reproduction and the sealed assessment are **NOT RUN**.

### Commands and evidence

The commands below record the final run names and import roots. Run the sections separately from the repository root in the same shell. The build, study and packaging commands require fresh destinations when repeated. All successful checks below exited zero. The [reproduction guide](../../research/response/README.md#reproduction) uses new names. Keep the existing private outputs. Earlier trial fields, the first replay and recovery study are in `.local/accuracy-03`, `.local/accuracy-04` and `.local/accuracy-guard`. The latter holds `fresh-replay.log` and `product-tests.log`. The final replay and build are in `.local/accuracy-05`. Use the existing scientific-solvers environment. No sealed observations are needed.

```sh
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
x=research/response
out="$(realpath .local/accuracy-05)"
bash "$x/reproduce.sh" accuracy-05
python -Bu "$x/review.py" "$out" .local/accuracy-03
REPLAY_CPU=4 bash "$x/reference.sh" accuracy-05
REPLAY_CPU=4 bash "$x/extensions.sh" accuracy-05
PYTHONPATH=src:. python -B "$x/portable.py" --root "$out" --full --save "$out/portable.jsonl"
bash "$x/portable.sh" accuracy-06
cmp "$out/portable.jsonl" .local/accuracy-06/measurements.jsonl
sha256sum --quiet -c "$out"/{experiment,artifacts,reference,extensions}.sha256
taskset -c 6 python -B -m pytest -q
PYTHONPATH="$out/src:." python -B -m pytest -q -o pythonpath=. "$x/test_audit.py"
PYTHONPATH=src:. python -B -m pytest -q -s "$x/test_portable.py"
python -B -m pytest -q tests/test_response.py tests/test_transport_bounds.py
ruff format --check . tools/ss-os
ruff check . tools/ss-os
python -B -m mypy
python -B -m unittest discover -s tools -v
python -B -c "import json; from scientific_solvers.studies import catalog; print(json.dumps(catalog(None)))" | node scripts/check_language.mjs
python -B scripts/check_context.py
tools/ss-os validate
tools/ss-os next
git diff --check
```

Tests passed on the sources and extracted wheel, 1,246 each, including 29 response and transport tests. The additional record review passed 9 tests and the portable assessment passed 3. Ruff 0.17.1 checked 335 files for formatting and the repository for lint. Mypy 2.4.0 passed 150 sources. All 15 OS tests passed. The language check verified 2,052 messages, 182 templates and 52 catalogue entries. No UI change required a new browser test. The context check verified 93 Markdown files and 863 local links. The OS validates 24 historical packages with no eligible S card. It excludes the current product. The frozen implementation reproduced the numerical records and actions of all 21,450 attempts including the expected 12 unsuccessful fault injections. See `review-supplements.log`, `portable-review.log`, `from-scratch.log`, `review-live.log` and `delivered-verification.log`. The fresh standalone run disabled optional solver, training and plotting imports. The largest timed worker used 1,150,296 KiB RSS including the wheel tests. Saved work used about 3.77 GiB and recorded process CPU time was under 4,000 seconds across development and verification.

The first pilot preparation failed before scheduling because its source manifest contained tuples. Use of JSON values fixed that preflight. The retained next pilot ran all 480 calls. An early private archive verifier omitted the new guide and figure from its expected list. The corrected verifier checked both documents and every other member against the working tree. Formatting and import-order findings were fixed before final checks. The protocol is append-only through the fit and gate choices. Private copies `plan-protocol.md`, `train-protocol.md` and `before-handoff.md` preserve the original hashed prefixes.

### Local deliverables

```sh
taskset -c 4 .local/t008-reconstruction-01/env/bin/python -IB -m hatchling build -d "$out/build"
(cd "$out/wheel-check" && PYTHONPATH="$out/build/wheel" python -B -m pytest -o pythonpath=. -q)
python -B "$x/kit.py" "$out" "$out"/build/*.tar.gz "$out/kit"
(cd dist && sha256sum --quiet -c SHA256SUMS)
cd .local/scientific-solvers
sha256sum -c Scientific-Solvers-0.8.0.dev0-accuracy.zip.sha256
cd Scientific-Solvers-0.8.0.dev0-accuracy
sha256sum --quiet -c SHA256SUMS
PYTHONPATH=src:. python -B research/response/portable.py --full --save "$out/delivered-pairs.jsonl"
cmp "$out/portable.jsonl" "$out/delivered-pairs.jsonl"
```

Hatchling 1.32.4 built 122 wheel members and 241 source members. All 365 source archive links resolved. See `verify-build.log` and `wheel-tests.log`. The internal kit has 315 files including its digest list. Its [instructions](../../research/response/kit.md), product guide samples, all 60 four-route demonstrations, 30 recovery examples, 36-fit reconstruction, policy, interval calculation and standalone study were checked. Modified weights, changed policy and existing output paths were rejected. See `kit.log`, `kit-check.log` and `kit-negatives.log`. No old control weights were bundled.

| Object | SHA-256 |
| --- | --- |
| 648 live paths in `subject.sha256`, excluding this handoff and review | `aa5fa81fa8a8e3eb35d7a99a2db50e20a5906a080a7ba05dc64dfda211d53657` |
| 65 changed subject paths in `changes.sha256` | `41dbf786b24351f69c5f87b327de538e7ae01b36818dbedbecd523a93b5de55d` |
| Complete hybrid experiment sources | `f7e857646bfe8cddcb635e29d541aae9ba3f5389d5aa53866175dad4badc014a` |
| Calibrated policy | `cd6fa500c00eff8d5473d05bcf570d55429e62c86ff5406cc9f7ac1bf389e188` |
| [Final aggregates](../../research/response/results.json) | `8f191d2dad19435de578a9552b62612776d5c6ba169c26d8feb6cf13b8f2e5c5` |
| Standalone measurements | `4b58adf1089653c539b995b0cef375e7255fd4a8ad9efd66606454d5a44c51c5` |
| Wheel in `dist/` | `0f95ba57fde45388ccb33b2d8cb04925993cdd678aa63e7488abb846ba9bb163` |
| Source archive in `dist/` | `66c89b5a7cf0ff87afea535d5e0a485fb0e9def90b3c500db16eef22dbb7830a` |
| Private accuracy ZIP | `1f938093e2fd76cfbae90ff6bd30979029ab0825df24e504c465b9f2872d58ca` |

The manifests use SHA-256 lines sorted by repository-relative path over tracked and nonignored untracked live files. The handoff and review are bound by `.local/accuracy-05/handoff.sha256`. Next at S25, compare any bilateral written schedule with [revision 0.2](../project/test-schedule-v2.md) and check separate authorization, host, timing, budget and roles before a new freeze. Keep the 768 official fields sealed.
