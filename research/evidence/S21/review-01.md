# S21 · Codex self-review

Subject: b0ab054d0cd190e490ff13b182faf203165e3499a0c47a0df4511d39a17c3e9b

14 December 2026 · Separate review under the internal delegation.

Reviewed the nine outputs and repeated focused checks after submission.

```sh
set -e
python -m pytest -q -p no:cacheprovider -m '' tests/test_trajectory.py tests/test_coordinated_heat.py
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
for i in [1,2]:
    r=ds.decode(Path(f'.local/s21-{i:02}/validate.json').read_bytes())['records']
    bad=r[-1]['report']['details']['evidence']
    assert r[-1]['field'] is None and bad['partial_values']==r[-2]['field']['values'][:3]
    assert bad['attempts'][-1]['global']['ksp_reason']==-3
    assert all(a['step']==33 for a in bad['attempts'][-3:])
    assert max(abs(x-y) for x,y in zip(r[-2]['field']['values'][-1],r[-4]['field']['values'][-1],strict=True))<1e-9
PY
git diff --check
```

Exit 0. Eight tests passed. C1 covers all checkpoints, with both a global integration and an always-corrected partitioned trajectory. C2 checks signs of PETSc reasons, discrete energy and error histories. On both runs the failed prefix exactly equalled the successful rescue prefix. The final fields after correction versus cold recovery differed by less than 1e-9 nodally. A scalar projection imposes the balance law while a separate diagnostic monitors the remaining equation defect. Evidence is bounded to smooth inputs, one MPI rank and the declared short time interval. No final evaluation.

Verdict: accept
