# S13 · Codex self-review

Subject: ca9b2db1ffcbc88ba5add6fe1be8e6028d59857fcc3ba716f41336a8f6640caf

14 December 2026 · Separate review under the internal delegation.

C1 compared each of the six mean and maximum errors to the report. C2 confirmed a single controlled intervention and separate descriptive intervals. C3 verified the worker only captures outputs while the scoring process verifies the inventory first. Seven focused tests passed again and recomputed means and maxima match the report.

```sh
set -e
python -m pytest -q -p no:cacheprovider -m 'core or not core' tests/test_validation.py tests/test_comparison.py
python -B - <<'PY'
import json
from pathlib import Path
families=json.loads(Path("research/contracts/validation-results.json").read_bytes())["families"]
for family,case in families.items():
    for method in ("classical","neural"):
        rows=[r for r in case["pairs"] if r["route"]==method]
        print(family,method,len(rows),sum(r["relative_error"] for r in rows)/32,max(r["relative_error"] for r in rows))
PY
```

All exited 0. Costs are single-run development observations with different preparation and different accuracy. The reference-free correction did not improve continuous accuracy on its forced case. Preserve both limitations.

Verdict: accept
