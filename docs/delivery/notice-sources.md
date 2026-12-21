# Additional component evidence

**Private records • 14 December 2026 UTC**

The [component inventory](../../research/rehearsal/notices.json) examined 425 Conda packages and seven wheels for the CPU reconstruction. Fourteen components had no file in the reviewed notice locations. Two had a missing license field. One, `libptscotch`, was in both sets. The [supplementary record](../../research/rehearsal/notice-sources.json) traces all 15 distinct items and seven related packages. It preserves those gaps, original metadata and the six-part archive.

This check identifies actual bytes. It makes no decision about the license for this project, redistribution of third-party material, or which notices would satisfy a particular transfer. The [transfer review](review.md) remains open.

## What the sources contain

| Component and version | Additional local evidence | What remains to check |
|---|---|---|
| `trove-classifiers` 2026.9.21.13 | The wheel's existing `dist-info/licenses/LICENSE` starts with “Apache License” and “Version 2.0” on lines 1–2. The original inventory includes the notice. | The archive metadata field remains empty. |
| `libptscotch` 7.0.11 | Header `include/ptscotch.h` mentions CeCILL-C at line 6. The parent recipe has `CECILL-C` at line 221. The exact declared dependency `libscotch 7.0.11 int32_h9a00010_3` includes the English CeCILL-C text. Both packages have the same parent recipe digest. | The parallel component's own metadata and notice directory are still empty for these fields. Confirm applicability to the specific build and contents. |
| `libfreetype` and `libfreetype6` 2.14.3 | The first has no installed payload and depends on the second. Both share the parent recipe and version with `freetype`, which provides `FTL.TXT` and `GPLv2.TXT`. | Retain both documents. No license option was selected. |
| `libglu` 9.0.3 | `include/GL/glu.h` line 2 identifies SGI Free Software License B. | The header and the binary may have different coverage. |
| `libsqlite` and `sqlite` 3.54.1 | The packages share a parent recipe. `include/sqlite3.h` line 4 begins a copyright disclaimer. Both metadata fields say `blessing`. | Review the actual library, executable and enabled extensions separately. |
| `utfcpp` 4.09 | `include/utf8.h` contains copyright, grant and retention language. The record identifies the marker on line 11. | The check sampled one header. It does not cover every installed file. |
| Seven GCC components, 16.2.0 | See below. All seven share the same parent recipe as five related components in the environment. | Complete notice coverage for the associated payloads remains unresolved. |

### GCC family

- `libgcc-ng`, `libgfortran` and `libstdcxx-ng` have no installed members. Each declares a specific sibling build. The reviewed siblings supply runtime exception files.
- Headers `gcov.h` and `c++/vector` from `libgcc-devel_linux-64` and `libstdcxx-devel_linux-64` both mention the GCC Runtime Library Exception on line 17. The source record preserves their full paths.
- `conda-gcc-specs` and `libsanitizer` have installed members but lack a dedicated notice in the reviewed locations. A file named `LICENSE` in the `gcc` inventory is byte-identical to a parent recipe file with a BSD 3-clause heading. That file and the runtime exceptions do not establish full license coverage for the compiler family.

## Repeat the source check

The [reader](https://github.com/escapetiger/Scientific-Solvers/blob/6714fa890f4155ee7f06198ca721a00a4b18d903/scripts/trace_notice_sources.py) uses CPython 3.14 and the standard library. Run from the originating project with the local read-only reconstruction archives, installed headers and original notice store. These dependencies are deliberately outside the kit. The script checks the original inventory hash, original component map, archive hashes and recorded notice bytes before comparing selected package members and recipes. For six headers it also verifies the installed bytes against both the archive and its embedded path manifest.

```sh
set -eo pipefail
python -I -S -B scripts/trace_notice_sources.py | cmp - research/rehearsal/notice-sources.json
```

The [execution record](../../research/rehearsal/README.md) includes the command, negative tests and output digest. The supplement contains only identities, paths, line numbers and checksums, with no added binaries or copies of third-party headers. Changes in package selection or target platform call for a fresh component inventory.
