# S16 · First interim technical report audit

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `deb5fd8ff40a7dff12ea64e3ee68431cf869c255ff46805faca3122ff93fe2c5`.

```sh
set -eo pipefail
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
python -B - <<'PY'
import json,hashlib
from pathlib import Path
index=json.loads(Path("research/contracts/interim-1.json").read_bytes())
for name,digest in index["sha256"].items():
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest
assert all(index[key] is None for key in ["external_disposition","review_minutes","written_conditions"])
assert index["final_access"] is False
evidence={k:json.loads(Path(v).read_bytes()) for k,v in index["sources"].items()}
report=Path("docs/reports/interim-1.md").read_text()
review=Path("docs/reports/stage1-review.md").read_text()
assert "UNSIGNED" in review and "no meeting record" in review
assert evidence["certificate_draft"]["written_agreement"] is None
ds=evidence["table_1"]
models=evidence["training"]["trials"]
scores=evidence["table_2_and_forced_case"]
for family,case in ds["families"].items():
    roles=["train","validation","calibration","final_id","final_ood_parameter","final_ood_condition","final_ood_geometry"]
    counts=[case["roles"][role]["counts"]["QUALIFIED"] for role in roles]
    assert "| "+family.title()+" | "+" | ".join(map(str,counts+[sum(counts)]))+" |" in report
    assert f'{models[family]["step"]:,}' in report
    assert scores["models"][family]==models[family]["model_sha256"]
    for method,s in scores["families"][family]["summary"].items():
        row=f'| {family.title()} | {method.title()} | {s["passed"]}/{s["attempts"]} | {s["mean"]:.3%} | {s["worst"]:.3%} | {s["median_seconds"]*1000:.2f} |'
        assert row in report,row
forced=scores["families"]["poisson"]["forced"]
assert f'{forced["proposal"]["primary"]:.3%} to {forced["corrected"]["primary"]:.3%}' in report
assert f'{forced["execution"]["details"]["iterations"]} of {forced["execution"]["details"]["max_iterations"]}' in report
assert f'{ds["bytes"]:,}' in report
print(len(index["sha256"]),"hashes, 3 allocations, 3 model identities, 6 score rows and 1 forced trace")
PY
```

All commands exited 0. C1 matched 21 file hashes, three allocations, three model identities, six validation rows, forced correction iterations and errors. The earlier G1 check correctly returned PENDING with S16 still in progress. C2 reviewed R01–R12 and the first three Stage 1 rows in the requirements matrix against [the report](../../../docs/reports/interim-1.md) and [the review record](../../../docs/reports/stage1-review.md). Records cover benchmark settings, quality limits, proposal status, outstanding engineering and contractual items. No minutes, signatures, feedback, client reproduction or external transfer were recorded. Next check cumulative readiness and open the independent calibration comparison.
