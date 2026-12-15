# S14 · Schedule audit

14 December 2026 · main ed9c229 with prior uncommitted changes · scientific-solvers Python 3.14.8 · pre-check `fd80c0638b875c20b832c24229f92f644d9c5100106dc2f37c1ced75077604da`.

```sh
set -eo pipefail
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
import math
from scientific_solvers import dataset as ds
from scientific_solvers.splits import COUNTS
d=ds.decode(Path("research/contracts/test-definition-draft.json").read_bytes())
raw=Path(d["schedule"]).read_bytes()
assert ds.digest(raw)==d["schedule_sha256"]
assert d["status"]=="UNSIGNED_PROPOSAL" and d["written_agreement"] is None
assert not d["final_access"] and d["stage3_bracket_resolution"] is None
assert "§3.6.2(a)" in raw.decode() and "no bilateral written record" in raw.decode()
assert d["population_counts"]=={k:v for k,v in COUNTS.items() if k.startswith("final")}
assert len(d["families"])*len(d["methods"])*sum(d["population_counts"].values())==3072
assert d["transient_times"]==ds.TIMES
examples=[("SUCCESS",[(.1,2)]),("SUCCESS",[(1e-14,1e-12)]),("SUCCESS",[(.03,1),(.06,1),(.04,1)]),("TIMED_OUT",[]),("FAILED",[])]
measured=[]
states=[]
for status,pairs in examples:
    if status!="SUCCESS" or any(n<=d["norm_floor"] for e,n in pairs):
        states.append("UNVERIFIED")
        continue
    error=max(e/n for e,n in pairs)
    measured.append(error)
    states.append("PASS" if error<=d["id_limit"] else "FAIL")
assert states==["PASS","UNVERIFIED","FAIL","UNVERIFIED","UNVERIFIED"]
assert states.count("PASS")/len(examples)==.2 and math.isclose(sum(measured)/len(measured),.055)
assert .1<=d["ood_limit"]<math.nextafter(.1,1)
print(states,measured,"no final access")
PY
```

All commands exited 0. Read [draft revision 0.2](../../../docs/project/test-schedule-v2.md) against A4 in the [decision register](../../../docs/project/decision-log.md), the source register, S09 counts and S13 validation results. C1 covers equality, near-zero, transient exceedance, timeout and failed execution. C2 gives one pass, one measured failure and three unverified outcomes, 1/5 attainment and 5.5% mean over two measurable examples. C3 preserves the unsigned schedule, unresolved Stage 3 clause and access boundary separately. No final use, external agreement, target reconstruction or witness. Next demonstrate the private interfaces.
