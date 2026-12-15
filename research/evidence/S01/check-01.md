# S01 · Initial review checklist

14 December 2026, 20:38 UTC+08. Codex, local Python 3.14.4, main at `ed9c229c1fccf44ef06c703a3e8e5fd4606aedc8`. The uncommitted worktree includes the pre-existing planning and OS revisions. The two S01 outputs are [the decision log](../../../docs/project/decision-log.md) and [the discussion draft](../../../docs/project/test-conditions.md). No scientific jobs, external requests or environment changes.

Pre-check digest from `tools/ss-os begin S01` (exit 0) was `948106fe58d0309ec56da7ccbdccc65a178df932161804c1b83f4f52ffd07a52`.

## Manual checklist

- **C1 · PASS**. Compared the registered local brief and owner entry to the log using zero-based XML paragraph numbers. G1–G3 and A1–A3 match B12–18, B36, B41 and B43–47. A4–A6 follow B5–11, B19–26, B46 and B49–53. C1–C3 follow the owner's schedule, B31 and B33–36. I1–I4 include the pre-signature list, documentation gaps and separate ownership, transfer and publication questions from B5–11 and B27–32. Checked the historical inventory against the December reports. No signature, investigator, acceptance or licence grant inferred.
- **C2 · PASS**. Read each open item with its affected work. Final testing waits for written terms and authorized access. Client dates and quotas remain open without blocking mathematical design. Confirmed draft items 1–4 map to A4, A5 and A6. Compared all three families and their shift ranges to the bounded specifications. Per-case full hybrid attainment and repeat counts are proposals. At the reference floor the ratio is absent. A 6% maximum ID error fails even when the last value is 4%. Verified 5% after recovery is at the limit. Nine passes and one timeout give 9/10, with the timeout duration retained. These are manual examples.
- **C3 · PASS for withholding dates**. No confirmed start was found in the supplied sources. The internal kickoff did not populate any formal date. Checked the three review months and the active-day arithmetic independently below. Verification of absolute dates is **NOT RUN** pending a dated start and counting rules.

## Reproduction from the repository root

The following local check needs the private brief. It reads the registered original without copying any client text. Both Python invocations exited 0.

```sh
python3 -B - <<'PY'
import hashlib, re, tomllib
from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as ET

brief = Path('Project_1_Scientific_Solvers.docx')
assert hashlib.sha256(brief.read_bytes()).hexdigest() in Path('docs/references/sources.md').read_text()
with ZipFile(brief) as z:
    root = ET.fromstring(z.read('word/document.xml'))
p = [''.join(t.text or '' for t in x.findall('.//{*}t')) for x in root.findall('.//{*}p')]
plan = tomllib.loads(Path('research/plan.toml').read_text())
log = Path('docs/project/decision-log.md').read_text()
draft = Path('docs/project/test-conditions.md').read_text()
rows = {r[0]:r[1:] for l in log.splitlines() if re.match(r'^\| [ACIG]\d ', l)
        for r in [[s.strip() for s in l.split('|')[1:-1]]]}
assert set(rows) == set('A1 A2 A3 A4 A5 A6 C1 C2 C3 I1 I2 I3 I4 G1 G2 G3'.split())
for key, row in rows.items():
    assert 'OPEN' in row[-2] and set(re.findall(r'S\d\d', row[-1])) & plan['tasks'].keys()
    if not key.startswith('G'):
        refs = re.findall(r'B(\d+)(?:–(\d+))?', row[0])
        assert refs and all(p[n] for a,b in refs for n in range(int(a), int(b or a)+1))
print('Brief digest matched, 13 decision rows and 3 open windows with task references')
days = 0
for name, task in plan['tasks'].items():
    days += task['days']
    for gate, spec in plan['stages'].items():
        if name != spec['tasks'][-1]:
            continue
        slot, window, date, _ = rows[gate]
        m = spec['review_month']
        assert slot == f"{name} · day {days} · D{task['month']}"
        assert window == f'End of M{m}' and date == 'OPEN'
        assert f'Month {m}' in p[12 + 2*int(gate[1])]
        print(gate, slot, window, date)
remaining = sum(t['days'] for k,t in plan['tasks'].items() if k >= 'S25')
targets = (plan['early_target_days'], 6*plan['working_days_per_month'])
assert [t-days for t in targets] == [4,24] and days-6*15 == 6
assert [t-remaining for t in targets] == [69,89] and 80+remaining == 111
assert all(x in log for x in ('day 69','day 89','day 111'))
assert all(x in p[26] and x in draft for x in ('5%', '10%'))
assert 3*4*4 == 48 and '48 reporting cells' in draft
assert sum([0.03125, 0.0625, 0.09375, 0.0625]) == 0.25
print('96 active days, 31 after S24, 4 or 24 reserve, aligned M4 scenario 111, 48 cells')
PY
python3 -B - <<'PY'
from pathlib import Path
for name in ['decision-log', 'test-conditions']:
    s = Path(f'docs/project/{name}.md').read_text()
    assert s.endswith('\n') and not any(l.rstrip() != l for l in s.splitlines())
    print(name, len(s.splitlines()), 'lines, whitespace clean')
PY
```

```text
Brief digest matched, 13 decision rows and 3 open windows with task references
G1 S16 · day 39 · D3 End of M4 OPEN
G2 S24 · day 65 · D4 End of M6 OPEN
G3 S32 · day 96 · D6 End of M8 OPEN
96 active days, 31 after S24, 4 or 24 reserve, aligned M4 scenario 111, 48 cells
decision-log 53 lines, whitespace clean
test-conditions 59 lines, whitespace clean
```

| Command | Exit | Observation |
|---|---:|---|
| `python3 -B scripts/check_context.py` | 0 | 42 Markdown files, 190 local links, 32 task cards |
| `git diff --check` | 0 | Tracked diff clean of whitespace errors. The two new files were checked separately above. |
| `tools/ss-os validate` | 0 | 32 tasks, 3 stages, 9 interfaces, one start event, zero verified packages |

All local command checks took under a second each. Client confirmation, numerical runs, training, environment reconstruction and transfer are outside this review. Next, submit the unchanged subject for separate self-review and owner disposition.
