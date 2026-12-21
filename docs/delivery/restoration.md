# Verified local kit

**Private development snapshot • 14 December 2026 UTC**

The archive is `.local/study-pack-main-01/scientific-solvers-private.zip` in the originating workspace. Keep `unpack_kit.py` and `inventory-summary.json` from the same directory. The private root is excluded from Git. The archive is unencrypted and includes selected models, authorized data and complete development traces. Access is limited to the local account. No external transfer, client session, receipt or publication occurred.

Start with the [research report](../reports/final-research.pdf), [interactive study](../reports/study-explorer.html), [numerical replay](../reports/reproduction.md) and [technical assessment](development-review.md). The [restoration record](../../research/rehearsal/restoration.json) binds the actual archive and the separately tested copy. The [run log](../../research/rehearsal/README.md) contains the detailed commands.

## Verify the archive without extracting it

Run from the originating project root. Compare the digest values with your trusted record before relying on them. The reader needs only Python 3.14 and the standard library. The command at the end checks every archived file. In this read-only mode `copy_verified` is false because no extracted copy was requested.

```sh
set -e
cd .local/study-pack-main-01
READER_SHA256=9109d1aa747e0d23665bbf9dbb9bd7995e39af3478fcc5bb9474b4a1782206af
KIT_SHA256=a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952
printf '%s  %s\n' "$READER_SHA256" unpack_kit.py | sha256sum --check
printf '%s  %s\n' "$KIT_SHA256" scientific-solvers-private.zip | sha256sum --check
python -I -S -B unpack_kit.py scientific-solvers-private.zip --sha256 "$KIT_SHA256"
```

To extract a new copy, follow the [local guide](local-replay.md#1-check-the-recipient-copy) with the same digest values and a fresh destination. The recorded copy `.local/study-restore-main-01/` now includes additional replay and analysis outputs. The exact-tree check is for a newly restored tree, before any such additions.

## What was restored

| Part | Payload files | Bytes | Contents |
|---|---:|---:|---|
| A | 123 | 971,653 | Python toolbox, wheel, tests, examples and replay utilities |
| B | 28 | 765,852 | Selected neural operators, training and preprocessing |
| C | 1,374 | 130,793,021 | Authorized benchmark fields, definitions and generators |
| D | 735 | 8,624,514 | Technical documentation, environment declarations, provenance and notices |
| E | 11 | 56,642 | Two interim reports, presentation notes and evidence records |
| F | 98,598 | 823,962,958 | English development research report, supporting results and scripts |
| **Total** | **100,869** | **965,174,640** | Excludes the embedded inventory |

The archive itself is 851,499,704 bytes. The inventory SHA256 is `9665e4521e97b8530a2ca2babcfa6b00fec2e38b7c23d67bad6d73b71f21e7ee`. The [package index](../../research/rehearsal/review.json) binds the portable evidence through G2 and the independent review of S25–S32. The snapshot contains the uncommitted source state based on `ed9c229c1fccf44ef06c703a3e8e5fd4606aedc8` through [event 141](../../research/runs/000141.json). Later observations about the copy reside outside it to avoid a self-referential digest.

The package inventory includes 1,359 data files and 21 model-bundle files. These cover 672 training, validation and calibration fields and three selected checkpoints. The original source document from the client, the reserved data directories and all 768 of their fields were excluded. The [component inventory](../../research/rehearsal/notices.json) covers 425 native archives and seven wheels with 456 distinct notice blobs. Fourteen components had no notice in the reviewed locations and two lacked a direct license field. The [rights and transfer review](review.md) remains open.

## Verification sequence

1. The reader verified the archive digest, membership, payload hashes, roles, modes, links and directories during restoration. A second read-only check repeated the comparison before use. Unit 892 had a recorded empty worker directory. Its interrupted state and the partial files for unit 1070 were preserved.
2. On the separate copy, the development OS checked 141 journal entries and 24 verified packages. The 46 study tests passed, including damaged-archive, missing-member, altered-report and incomplete-replay checks. The standard-library review checked all 12 requirement rows and their evidence without using a Git directory.
3. In the existing read-only CPU prefix the packaged wheel passed 183 core and 83 numerical checks. The real-CUDA check was skipped. The 12 public examples all passed, and the 24-request recovery exercise reproduced the original signature. All 672 permitted reference fields and three checkpoint reloads matched.
4. The restored replay took 566.87 seconds. It reran all 6,142 available nominal queries and 36 injected events. The 6,154 complete fields matched byte for byte. It preserved the eight missing timings and the two skipped primaries. All 96 nominal cells reconciled to within 2.221e-16 on the error summaries. A separate comparison of the two ordered replay logs agreed on every field other than elapsed time.
5. The standalone comparison and private field views both passed the browser checks at 390 and 1,280 pixels. All ten screenshots were byte-identical across the two copies. The views require no server. Open the following files from the restored project root.

   - `docs/reports/study-explorer.html` compares 12 populations, 1,296 contrasts and projected costs.
   - `.local/study-main-01/fields/index.html` demonstrates 38 selected examples with 464 frames and the 36 controlled interventions.

6. Using the source interfaces in the restored project and the original development interpreter, all 12 command-line examples reproduced the fields, actions and statuses from the extracted wheel. The [toolbox guide](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/docs/development/toolbox.md) Python example for heat directly accepted a trajectory with a measured error of 0.20818%. Its transport example on the longer interval corrected the field and then accepted it. The measured error was 0.36952%. These are usage checks outside the experiment.
7. The offline programs reassessed the original 24,612 scheduled queries. They recovered all 24,604 returned timings and kept units 892 and 1070 flagged. The independent physical integration checked 6,154 complete fields and all 96 nominal cells. No grade changed. The largest absolute difference for a primary error was 2.182e-13.
8. The observations were byte-identical to the original. So were all 10 CSV tables containing 3,332 rows and all five PNG plots. A new assessment date, analysis durations and dependent hashes account for the differences between export records. After these operations a second pass over every original member confirmed its digest, mode, size and link count.
9. The eight new directories contain 177 files totaling 139,586,783 bytes. The local verification command below checks those files separately, as well as the six original groups. The [notice supplement](notice-sources.md) and [Poisson timing investigation](../reports/poisson-timing.md) are later work in the originating workspace. Neither changes a number in the research report.

## Recheck the results in the working project

Run the [read-only verifier](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/check_restored_study.py) from the current project root with Python 3.14. Both commands use the standard library and local verification code. The verifier is dated to this development state and requires the three post-archive records. Inside the snapshot itself, use the [original local guide](local-replay.md).

```sh
PYTHONPATH=tools python -S -B scripts/check_restored_study.py
PYTHONPATH=tools python -S -B scripts/check_restored_study.py --local
```

The first command checks the development evidence and its links to the recorded restoration, notice sources and timing probe. It does not open private files. The second additionally checks the actual private archive, reader, inventory summary, restored payload, replay, browser checks and regenerated analysis. It verifies all paths in this recorded copy, including the empty worker and the exact set of new outputs. It never runs the solver or repeats a benchmark.

The new output tree digest is `d184bb9d8a83009cacea2c262702c021d39d8d25b5d400348588196f8426a1c2`. It covers relative names, private directory membership, file modes, lengths and SHA256 values. A fresh replay has different timestamps and may use a different local cache. Compare numerical results following the [reproduction procedure](../reports/reproduction.md) in a separate fresh copy. Keep the recorded copy unchanged.

## Remaining conditions

The two local copies share a host and disk. Neither an independent machine nor recovery after device loss was tested. The client has not witnessed the replay or acknowledged receipt. No service was used for this study. Written [test conditions](../project/test-schedule-v2.md) and separate final access authority remain the first dependencies for the formal campaign. No part of this verification opens the reserved fields or awards formal G3 credit.
