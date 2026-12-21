# Selecting one workbench language

On 18 December 2026 in Asia/Shanghai the owner clarified the [previous display request](bilingual.md). Provide a switch between Simplified Chinese and English. Show one language at a time in each of the four workspaces. Codex is the sole implementer and delegated reviewer under `docs/development/workflow.md`.

## Scope and plan

1. Preserve existing English preferences. Use Chinese on first visit, after a former paired preference and when a setting is missing or unavailable. Remember explicit choices when storage is available. Update page language, labels, accessible names, live content, validation, native choices and figures without leaving the workspace.
2. Keep the two search vocabularies available. Preserve user input, native option values, model titles, math, identifiers, serialized setups, machine-readable exports and running jobs. Remove paired layout and rendering code. Avoid application state derived from translated UI strings.
3. Exercise both languages on isolated services, including switches in a running job, storage failures, file loading, repeated switches, exported figures, native choices, saved studies and narrow screens. Review the exact product separately. Verify a private rehearsal with the existing records before handoff.

Use the current interpreter and browser, the existing local CJK font, private working copies under `.local/language-01`, at most four concurrent check suites, one BLAS thread per process and at most 2,000 training updates per small local test fit. Use development and synthetic inputs only. No installation, remote calls, sealed data, changes to numerical policies, publication or Git submission. Preserve the existing checkout and idle service until the replacement is checked. Never interrupt a running job.

## Evidence and handoff

Codex implemented the switch, performed a separate read-only review and accepts 0.7.0.dev2 for internal development on 18 December 2026 in Asia/Shanghai. The owner selected one language at a time. Codex selected the Chinese default and preference migration in `docs/architecture/decisions/ADR-0012-language-switch.md`. See the [usage guide](../workspaces.md#language-and-search) and separate [Chinese](../reports/workspaces-zh.png) and [English](../reports/workspaces-en.png) screenshots from the tested wheel.

- The starting checkout had 422 changed paths on `main` at `6714fa890f4155ee7f06198ca721a00a4b18d903`. The 237-file predecessor inventory and its handoff matched before work began. The reviewed 241-file subject has SHA-256 `097c773c88259a4ed761db30fc02e290b602511a9417ef2b8d230f185d113b4a`. This handoff is checksummed separately. The wheel has SHA-256 `99d46c8f5225a71b6deb83ea91ed5b9e505a90231ca3cf86aec30cb9e88841bf`.
- The review covered original strings, values and preference handling in `workbench/static/language.js:44–154`, literal names in `controls.js:22–38`, `composition.js:95,206` and `operator-forms.js:271`, and plot captions in `caseplot.js:42`, `compare.js:138` and `convergence.js:58`. Review and testing caught English text in the filename search prompt and model descriptions, a repeated code token in the dataset guide and a narrow header overflow. The corrections passed the affected checks. Switching preserves native form values, selection, progress, zoom and model identity.
- All numerical, training and scoring code matched the predecessor. Changes to package Python files are confined to the version, CLI help and docstrings. The reviewed wheel matched all product files including 28 browser assets. Python and browser imports remain acyclic. A syntax tree comparison matched 156 selected calls and API literals across 21 browser modules. The catalogue check covered 2,052 messages, 182 formats and all 52 equation and method entries.
- Source and isolated wheel runs each passed 1,217 tests. An earlier concurrent wheel run ended with signal 15 before completion. Only the complete rerun in a separate directory without a source tree counts. Formatting, lint, type, JavaScript syntax, context links and all 15 development OS tests passed. The field readers agreed within `3e-15` on 4,785 probes across 243 fields. This is an interpolation check, independent of PDE accuracy.
- Two Chromium 156 runs passed six workflows each, with 760 layout checks in Chinese and 760 in English. The language suite passed 20 further layout checks. It exercised the earlier preference, blocked storage, input composition, active language, translated errors, filename and option values and draft serialization. The workflows included all 375 preset names, actual small fits and solves, pause and resume, stopping a group, routing, scores, field plots and exported figures.
- The restoration rehearsal compared 20 completed jobs, 37 NPZ and JSON pairs, 10 comparisons, three operator experiments and 114 local files including 87 models. The read-only browser opened all 20 jobs. All 680 entry layouts across 85 widths passed. An independent pass made 108 language changes at 18 workflow steps, comparing 454 control states and 1,543 message occurrences. The switches issued no requests.

### Verification commands

Use the existing environment with `PYTHONPATH=src` and `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`. In the following checks, `B` is the absolute private evidence directory `.local/language-01`. The first group ran from `$B/dev`. The isolated wheel directory contains the same examples, tests, scripts and configuration. See the [command registry](../COMMANDS.md) for portable instructions.

```sh
ruff format --check . tools/ss-os
ruff check . tools/ss-os
python -B -m mypy
python -B -m pytest -q
(cd "$B/wheel-check" && PYTHONPATH="$B/build/wheel" python -B -m pytest -o pythonpath=. -vv)
python -B -m unittest discover -s tools -v
python -B scripts/check_context.py
python -B -c "import json; from scientific_solvers.studies import catalog; print(json.dumps(catalog(None)))" | node scripts/check_language.mjs
python -B scripts/check_examples.py --probes | node scripts/check_fields.mjs
node --expose-internals "$B/contract.cjs"
python -B "$B/review.py"
```

The two disposable wheel services used separate copies of the 85 prepared weights and a synthetic advection observation fixture. Set `CHROME_HEADLESS_SHELL` and `CJK_FONT` to existing local files. The browser alone received a read-only font mount. Never run these submission tests on a service with personal work.

```sh
python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --font "$CJK_FONT" --port 8892 --language --output "$B/wheel-zh-language"
for suite in workspaces operators basics fem comparisons observe-training
do
  python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --font "$CJK_FONT" --port 8892 --"$suite" --output "$B/wheel-zh-$suite"
  python -B scripts/browser.py --browser "$CHROME_HEADLESS_SHELL" --font "$CJK_FONT" --port 8893 --english --"$suite" --output "$B/wheel-en-workflows-$suite"
done
```

See `source-final.log`, `wheel-independent.log`, `wheel-zh.log`, `wheel-en-workflows.log`, `field-check.log`, `context-tests.log`, `exact-review.log`, `range-four.log`, `roundtrip-a.log`, `restore-history.log` and `preflight-snapshot.log` under `B`. The private transfer guard checks the checkout, idle loopback service, snapshots, files, model checksums and restored copy before exchanging the 39 selected paths. Use these checks in the checkout immediately after transfer and before new work.

```sh
sha256sum --quiet -c "$B/subject.sha256"
sha256sum --quiet -c "$B/handoff.sha256"
python -B "$B/verify_service.py" 8765 src "$B/live-a"
python -B "$B/review.py"
python -B scripts/check_context.py
tools/ss-os validate
tools/ss-os next
git diff --check
```

The wheel and source archive belong in `dist/`. The private offline package `.local/scientific-solvers/Scientific-Solvers-0.7.0.dev2.zip` uses only the original 85 prepared weights and excludes personal trials, datasets and history. No Git submission, publication, client approval or new scientific claim follows. Chinese requires local glyph support. Unknown diagnostics and identifiers keep their original wording. Long names on phones can require opening a native menu. When adding the next view, check single-language labels and saved input identity in both languages.
