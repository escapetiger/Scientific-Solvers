# English and Simplified Chinese in the four workspaces

On 17 December 2026 the owner requested a bilingual presentation of the existing workbench. This product task follows [the four workspaces](workspaces.md). The historical study queue is separate. Codex is the implementer and delegated reviewer under the internal workflow in `docs/development/workflow.md`.

## Scope and plan

1. Inventory the authored views, live events, field and method metadata, scientific labels and errors. Keep English names visible and add Simplified Chinese equivalents by default. Retain a reversible English view. Keep the locale independent of simulation and training state, serialized configurations and measurements.
2. Apply a local terminology catalogue at the presentation boundary. Cover navigation, choices, explanatory text, handoffs, validation, running jobs, experiments, scores and inspection. Keep equations, symbols, identifiers, filenames, model names and user data intact. Supply accessible names for icon-only controls. Use no remote translation or fonts.
3. Test direct entry, mode persistence, keyboard access, state changes during calculations, charts, model reuse, invalid inputs and exports. Check both presentation modes at desktop and narrow widths. Inspect rendered pages with an existing CJK font. Verify compatibility with the API and prior saved work.
4. Review the exact subject, deliver the tested web assets and verify the local service. Preserve all pre-existing records. Document limits and evidence.

Use the current scientific-solvers environment and existing browser. Use private copies under `.local/bilingual-01`. Limit checks to local development fixtures, at most four concurrent suites, one BLAS thread per process and at most 2,000 training updates per small fit. Do not change scientific policies, access sealed inputs, install software or publish. Recheck the checkout and current service before transfer. Defer any transfer that could interrupt a job or discard a record.

## Evidence and handoff

On 17 December 2026 in Asia/Shanghai, Codex implemented the change and separately reviewed the exact submission. Codex accepts 0.7.0.dev1 for private local development under the internal delegation. The owner requested a bilingual interface. Codex chose the paired default, browser preference, local terminology and in-place switching. See [language and search](../workspaces.md#language-and-search) and `docs/architecture/decisions/ADR-0011-bilingual-workbench.md`. This acceptance conveys no external approval or scientific certification.

- The starting checkout had 412 changed paths against `6714fa890f4155ee7f06198ca721a00a4b18d903`. The previous 226-file product and both handoff documents passed their integrity checks. Work took place in a separate copy. The 237-file review inventory has SHA-256 `3d1a7dca22273d3fd53f1dda5acb2ce5eb293ceccf636a55bea56168dc0baf50`. This handoff has its own checksum. The reviewed wheel has SHA-256 `811553307d7164572265b41014bc51e138d5945acf2bb844c78f3316769b87f1`.
- The read-only pass compared the numerical, training and scoring sources with the earlier inventory. Python library changes are confined to the version, help and docstrings. The Python and JavaScript dependency graphs remain acyclic. A syntax tree comparison of 156 selected calls and API literals in the original 17 browser modules matched after accounting for the translated preview warning. The extracted wheel matched every product source and all 28 browser assets.
- The catalogue check passed for 2,052 unique entries, 182 formats and names and descriptions for all 19 Basics, 11 PDEBench and 22 FEM entries. Both source and wheel passed 1,217 tests each. Formatting, lint, type checking, JavaScript syntax, documentation links and 15 development OS tests passed. The generated field check sampled 4,785 points in 243 fields. The largest interpolation discrepancy was below `3e-15`. This compares two field readers and gives no new evidence of PDE accuracy.
- Chromium 156 passed six workflow suites in each display mode, with 760 layout checks per mode. The language suite added 20 checks. Tests covered restricted browser storage, input composition, search, invalid drafts, preserved plans, running jobs, training, handoffs, scores, figures, zoom and downloads. The [screenshot](../reports/workspaces-bilingual.png) came from the disposable wheel service. The four entry screens passed another 680 layout checks across 85 widths from 320 to 1,921 pixels in both modes.
- A private restoration rehearsal verified 20 prior jobs, 37 pairs of field files, 10 comparisons, three operator experiments, 87 models and checksums for 114 files in the model directory. The browser opened all 20 jobs, switched languages and checked zoom on the fields without submitting a job. The local transfer guard rechecks the original checkout, idle service, snapshots, model tree, reviewed files and restored service before updating the 46 selected paths. Keep snapshots and the bundle private. Save results before ending an ordinary service.

### Reproduction and local records

Use the current environment with `PYTHONPATH=src` and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. The [command registry](../COMMANDS.md) describes browser prerequisites. The following checks ran in the development copy. `ROOT` is the checkout and `B` is the absolute path to `.local/bilingual-01`. Private helpers and evidence are outside the source distribution.

```sh
ruff format --check . tools/ss-os
ruff check . tools/ss-os
python -B -m mypy
python -B -m pytest -q
PYTHONPATH="$B/build/wheel" python -B -m pytest -o pythonpath=. -q
python -B -m unittest discover -s tools -v
python -B scripts/check_context.py
python -B -c "import json; from scientific_solvers.studies import catalog; print(json.dumps(catalog(None)))" | node scripts/check_language.mjs
python -B scripts/check_examples.py --probes | node scripts/check_fields.mjs
node --expose-internals "$B/contract.cjs"
python -B "$B/review.py"
```

The wheel services on 8892 and 8893 used separate copies of the 85 prepared weights and a synthetic advection observation fixture. Set `CHROME_HEADLESS_SHELL` and `CJK_FONT` to existing local files. The read-only browser font mount remains outside the package. Use the following checks on disposable services only.

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --font "$CJK_FONT" --port 8892 --bilingual --output "$B/wheel-zh-bilingual"
for suite in workspaces operators fem comparisons basics observe-training
do
  python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --font "$CJK_FONT" --port 8892 --"$suite" --output "$B/wheel-zh-$suite"
  python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --font "$CJK_FONT" --port 8893 --english --"$suite" --output "$B/wheel-en-workflows-$suite"
done
```

See `frozen-checks.log`, `wheel-tests.log`, `wheel-zh.log`, `wheel-en-workflows.log`, `native-fields.log`, `review-context.log`, `contract.log`, `range-final.log`, `pre-ui-final.log` and `restore-verify.log` under `B`. Local distribution checks use `artifacts.py` to verify wheel records, source contents and relative links, and `pack.py` to check the 85 original prepared models. The wheel and source archive belong in `dist/`. The standalone bundle belongs at `.local/scientific-solvers/Scientific-Solvers-0.7.0.dev1.zip`. It excludes personal trials, data and history. The post-transfer checks use the following commands from the checkout before any new work arrives.

```sh
sha256sum --quiet -c "$B/subject.sha256"
sha256sum --quiet -c "$B/handoff.sha256"
python -B "$B/verify_service.py" 8765 src "$B/live-b"
python -B "$B/review.py"
python -B scripts/check_context.py
tools/ss-os validate
tools/ss-os next
git diff --check
```

The paired display needs local Chinese glyphs. Unknown diagnostics stay in the original language. The portable checks cover Chromium and synthetic observation data. No client test, publication, Git submission, software installation or external translation service is involved. For the next new screen, add its authored labels and a switching test with a saved configuration before accepting it.
