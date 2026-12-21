# Delegated acceptance of the Poisson research baseline

On 2026-12-08 the owner delegated research, acceptance and local commits.
T005 is accepted as a reproducible trained baseline with a missed accuracy
target. The frozen T008 comparison, same-host CPU reproduction and private
research handoff are accepted. External delivery is withheld under T008's
rights/provenance stop condition. This records the delegated review. No external
client sign-off was supplied.

## T005 training and accuracy

The reconstructed CPU environment replayed all 2,000 updates with the retained
launchers, their recorded implementation versions and the original train/validation
inputs. The 200-update parent SHA256 was
`cf41ba753f832da8cfa5f02e49411adccca07d5153cb3bf3441a35d8dda5ee3f`.
The original selection rule again chose step 720. Its checkpoint SHA256 was
`f80b354ac4328b6155157ef555a39114648eb6ff49e8bdda41ebd3bce2ee6539`.
Both match the originals byte for byte. All 181 continuation evaluation records
and all four saved validation fields matched. The first replay attempt discovered
a missing control-arm initialization fixture before the first update. The
successful replay supplied the original control files in a new directory.

Four independent inference processes loaded the frozen checkpoint. Offline
continuous relative L2 errors, in frozen validation order, were 3.076195%,
11.840706%, 8.694774% and 1.316078%. The mean was **6.231938%** against the
predeclared **5%** development target. The maximum measured boundary error was
zero on every case. The replay repeated the original experiment. It made no
model selection or threshold changes in response to final results.

## T008 scientific comparison

The review matched the model, normalization, calibration and protocol hashes,
then checked for repeated group IDs, base IDs and physical parameter tuples across
8 training, 4 validation, 4 calibration and 7 final-role cases. All 23 were
distinct on each check. Final access logs recorded seven evaluation reads.
All six methods had three runs for each of the same seven problems. Offline
reassessment of all 126 saved fields reproduced the recorded continuous L2 and
boundary results. The table uses the **recorded October timings**. December
reassessed the fields and derived the medians again from the original observations.

| Poisson route | Cases meeting the target | Worst relative L2 | Median online ms |
|---|---:|---:|---:|
| Classical FEM | 7/7 | 0.3005% | 26.45 |
| DeepONet | 5/7 | 22.2662% | 16.92 |
| DeepONet with unconditional correction | 7/7 | 0.3005% | 57.30 |
| Full hybrid | 7/7 | 2.3696% | 62.55 |
| Classical Schwarz | 7/7 | 0.3005% | 28.85 |
| Neural-initialized Schwarz | 7/7 | 0.3005% | 57.74 |

In every repeat the controller accepted five predictions directly and corrected
the two that exceeded the per-case 5% ID or 10% OOD target. These were one ID
case and the geometry OOD case. No nominal full fallback was needed. The measured
classical route was both faster and more accurate than the full hybrid on this
set. Statistical coverage is four ID queries and one query per OOD condition.
The six-way comparison covers Poisson. Heat and transport retain their previously
tested classical transient scope. The [study](t005-t008-research.md) records
the timing boundaries, calibration size and cost assumptions.

The historical hybrid example read a calibration record that also carried offline
reference-error observations. Its controller used only the selected criterion,
but the example discarded some declared criterion fields on load. The example
now validates the schema, diagnostic version, mesh and tolerances and can run
using the [compact frozen settings](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/examples/poisson_criterion.json).
These settings retain the calibrated values and identities with no per-case
observations. The compact settings and historical record reproduced the same
field and actions (PREDICT, ACCEPT). Execution was SUCCESS, runtime validation
PASS and reference validation UNVERIFIED. Four-grid Poisson errors and convergence
rates also matched the original values exactly.

## Delivery and rights review

| Material | Provenance checked | Disposition |
|---|---|---|
| Project source, scripts, report and aggregate evidence | The 108 payload files matched the October manifest. All 109 archive members, including the manifest, matched their recorded bytes. Commit `273e502` preserves that source/evidence snapshot and its detached receipt. | Accepted locally. The repository has no project license or evidence granting external transfer of the source and report. |
| Generated data and trained weights | Frozen memberships, generator/catalog and normalization identities, model parent and selected checkpoint, continuous metrics and all 679 members of the private model/data backup checked. | Retained in the private research workspace. The source archive excludes weights and dataset fields. The local generation/training history establishes their origin. No external grant for these artifacts was evidenced. |
| Reconstructed native stack | Matched 425 installed name/version/build records to the reviewed transaction and cached package identities. 424 declare a license field. 405 have files in the cache's standard `info/licenses` directory, totaling 511 files hashed. | Inventory evidence for the tested environment. External bundles would require review of notices, embedded components and the actual files shipped. |
| Seven supplementary wheels | Verified each archive SHA256 against the pip installation report and hashed all 92 files declared by wheel `License-File` headers. Six wheels declare a license expression. | Wheels and the installed environment are outside the source archive. |
| Host CUDA runtime mapped by DOLFINx | The recorded runtime hash matches the current file. The host package database identifies `cuda-cudart-13-3` version `13.3.29-1` and supplies a copyright/EULA file. | Same-host CPU replay includes this host dependency. CUDA-free-host behavior, GPU environment reconstruction, other platforms and multi-rank MPI remain unverified. |

One native split package, `libptscotch 7.0.11 int32_hdf7b106_3`, lacks both the
installed license field and an `info/licenses` file. Its retained parent recipe
lists CECILL-C, and the matching `libscotch` package carries the referenced
CeCILL-C text. The 20 standard-directory gaps count only that location.
Path presence and metadata declarations alone do not settle redistribution
obligations. The full machine-readable dependency inventory is private and can
be recreated with the [notice inventory script](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/reconstruction_notices.py).
Its SHA256 for this reconstruction is
`475131284826075e9e0e8a41a5206ddcdb853662cb22a7b3f50eb05ac40b122e`.

Research and scientific limitation review is complete. A future external handoff
requires evidence of project rights for the specified recipient and artifacts,
plus applicable third-party notices. The selected technical scope does not
resolve that transfer. Remote CI was NOT RUN.

## Checks and reproducibility

The original scientific environment passed 132 core and 32 numerical/optional
tests. The previously reconstructed same-host CPU prefix passed 132 core and
31 numerical tests, with one CUDA-only skip. The December run used its installed
wheel and the current tests/examples. Ruff format, lint and strict mypy passed.
One import-spacing lint failure was corrected before the final checks. No new
environment installation was needed.

The private review workspace is `.local/acceptance-2026-12-08/`. Its `cpu.sh`
wrapper ran the installed interpreter with `-I -B` and isolated cache paths.
The following commands are the successful checks; the replay and example output
directories already exist. Choose fresh private destinations for a repeat.

```sh
# In scientific-solvers, from the repository root
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
ruff format --check .
ruff check .
python -m mypy
ruff check --isolated --select E4,E7,E9,F,I scripts/replay_poisson_training.py scripts/reconstruction_notices.py
python scripts/check_context.py
git diff --cached --check

review=.local/acceptance-2026-12-08
"$review/cpu.sh" core-final -m pytest -q -p no:cacheprovider -o pythonpath=
"$review/cpu.sh" numerical-final -m pytest -q -p no:cacheprovider -o pythonpath= -m 'integration and numerical'
"$review/cpu.sh" training-final scripts/replay_poisson_training.py --output "$review/training-final"
"$review/cpu.sh" validation "$review/replay-validation.py"
"$review/cpu.sh" poisson examples/poisson.py
"$review/cpu.sh" hybrid-final examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion examples/poisson_criterion.json --output "$review/hybrid-final"
"$review/cpu.sh" legacy-final examples/hybrid_poisson.py --checkpoint .local/t005-autonomous-01/selected.pt --criterion .local/t006-autonomous-03/criterion.json --output "$review/legacy-final"
"$review/cpu.sh" comparison "$review/review-comparison.py"
python3 -B scripts/reconstruction_notices.py .local/t008-reconstruction-01 > "$review/reconstruction-notices.json"
```

Backup04 is a local Git archive of the reviewed source commit, including the
report, updated example, reproducible training replay and dependency-notice
inventory script. Its separate receipt identifies the commit and archive SHA256.
The private model/data backup and the October source/evidence archive retain their
original identities. [Delivery inventory](../delivery/README.md)
