# S08 · Codex self-review

Subject: b82ec35e652e1899794bd15555dde53600b21b5ecd7664458ef61c48adc1e266

14 December 2026 · Separate review under the internal delegation.

Compared [the cost report](check-01.md), attempts and outputs against the three consumed reference contracts.

- C1 · One physical case per family with a declared failed heat prefix and retry. The transport attempt missed the 0.5% reference limit. It was refused and no replacement was attempted.
- C2 · Four exported fields matched fresh-process results with no forbidden imports. The poor validation score remains explicit and cannot support an accuracy claim.
- C3 · The retry, rejected transport attempt and training validation costs are visible. External timers and per-attempt timers overlap and must not be added.

Accept the pilot procedure only. S09 must account for unresolved transport accuracy before production generation.

Post-submission check, exit 0.

```sh
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
import json, hashlib
root=Path(".local/s08-01")
for family in ("poisson","heat","transport"):
    p=json.loads((root/(family+".json")).read_bytes())
    folder=root/family
    c=(folder/"catalog.json").read_bytes()
    assert hashlib.sha256(c).hexdigest()==p["catalog_sha256"]
    assert hashlib.sha256(Path(f"research/contracts/{family}-v1.json").read_bytes()).hexdigest()==p["manifest_sha256"]
    assert sum(f.stat().st_size for f in folder.iterdir())==p["stored_bytes"]
    assert len(p["attempts"])==len(json.loads(c)["attempts"])
    print(family,p["label"],p["stored_bytes"])
for i in range(8,12):
    a=json.loads((root/f"network/fresh-{i}.json").read_bytes())
    assert a["forbidden_imports"]==[] and a["execution"]["status"]=="SUCCESS"
    assert a["solution"]==json.loads((root/f"network/prediction-{i}.json").read_bytes())
print("four fresh-process fields agree")
PY
```

Verdict: accept
