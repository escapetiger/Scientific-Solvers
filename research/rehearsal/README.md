# Private development study • execution record

The [protocol](../../docs/development/rehearsal-protocol.md), [design](../../docs/development/research-matrix.md) and [OS handoff](../../docs/STATUS.md) govern the technical work related to S25–S32. Codex is the developer and internal reviewer under the [owner's delegation](../../docs/development/workflow.md). This separate record grants zero formal G3 credit. Only independent development groups enter these commands. No bilateral conditions, permission to access official test labels, external witnessing or transfer are recorded.

Run from the project root using the existing scientific-solvers Python 3.14 environment. The commands below document actual private run IDs. Each output is write-once. A new experiment requires a fresh ID and its own freeze digest. A new offline analysis requires a fresh child directory. The private root is excluded from Git.

## 14 December 2026 UTC • local preflight

The [historical check](../evidence/S23/check-01.md) and the [freeze](freeze.json) record 257 prior and 1,440 Stage 1 identities, disjoint from 24 integration and 768 rehearsal groups. Twelve denied development-reader requests covered every restricted role and family without mounting any labels. No official case was run. Membership, assignments and protocol byte identities appear in the freeze. This is a working-tree study. The base revision alone cannot reproduce it.

The launch smoke test covered three families and neural, classical and hybrid workers. The pilot used six integration groups with ID and parameter shifts. Nine regression checks covered damaged compressed and decoded records, interrupted dispatch, refusal to rerun or overwrite, invalid identities, receipt links, reordered assignments, strata, missing values, tolerances and lifecycle arithmetic. The calibration replay reproduced the existing cutoffs and supplied [one-time charges](lifecycle-inputs.json). All commands here are local. No production service or remote server participated.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -m 700 .local/worker-sample-01
python -B - <<'PY'
from pathlib import Path
from scientific_solvers.development import groups
from study.sandbox import request,run_worker,read
roster=groups("integration")
for i in [0,1,2]:
    g=roster[i]
    for m in ['hybrid','neural','classical']:
        case=request(g,m,None)
        root=Path('.local/worker-sample-01',g["benchmark"]+'-'+m)
        root.mkdir(mode=0o700)
        result=run_worker(root,case,6)
        if result['exit_code']:
            print((root/'worker.log').read_text()[-1200:])
            raise RuntimeError(result)
        print(g['benchmark'],m,round(result['seconds'],3),read(root/'done.json')['peak_bytes'],
            [round(read(root/(k+'.end'))['query_seconds'],4) for k in case['repeats']],
            sum(p.stat().st_size for p in root.iterdir()),flush=True)
PY
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.driver freeze study-pilot-01 --pilot --cpu 6
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.driver run study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.charges study-calibration-01 --cpu 6
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.evaluate study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --output assessed
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.statistics study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --input assessed
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.checks -v
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.audit study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --input assessed
```

The first offline pilot pass was retained in `assessment`. The pass in `assessed` added the work diagnostics before the main analysis code was frozen. Pilot outputs are engineering evidence only. No scientific configuration was fitted on them.

| Pilot check | Observed |
|---|---|
| Worker units, queries, interruptions | 66, 210, 0 |
| SUCCESS, FAILED, CANCELLED, TIMED_OUT | 198, 6, 3, 3 including deliberate interventions |
| Nominal primary PASS, FAIL, UNVERIFIED | 46, 2, 0 |
| Stress primary PASS, UNVERIFIED | 6, 12 |
| Repeat discrepancies | 0 |
| Wall time, peak worker RSS | 197.298 s, 703,012,864 bytes |
| Independent physical check | 54 fields, 48 nominal cells, zero grade differences, largest primary error difference 9.03e-14 |
| Pilot summary SHA256 | `0d6ccc60981c4a6b07a733b468296bec5c02089a912807c27a664d7a2344e02f` |
| Pilot independent check SHA256 | `0fcf74f573a5972149c5d0b5b1eb1b8209748be626d0c721cae45a8cf375c9be` |

## 14 December 2026 UTC • main freeze and launch

Study `study-main-01` has 6,180 fresh processes and 24,612 scheduled queries. SHA256 of the separately retained [freeze](freeze.json) is `9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704`. The actual launcher accepted that digest and rejected the all-zero digest with `Untrusted freeze digest`. The execution budget is in [event 136](../runs/000136.json). The first worker intent was recorded at 16:01:25 UTC. There was no competing benchmark. Light development checks during dispatch used a different core. The WSL host is shared and below the proposed memory minimum.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.driver freeze study-main-01 --cpu 6
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.driver check study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
if python -B -m study.driver check study-main-01 --digest 0000000000000000000000000000000000000000000000000000000000000000 2>.local/study-main-01/bad-digest.log; then exit 1; fi
grep -F 'ValueError: Untrusted freeze digest' .local/study-main-01/bad-digest.log
python -B - <<'PY'
from pathlib import Path
import hashlib,json
raw=Path(".local/study-main-01/freeze.json").read_bytes()
assert hashlib.sha256(raw).hexdigest()=="9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704"
record=json.loads(raw)
print(record['membership'],record['environment']['visible_bytes'],record['access']['release'])
with Path("research/rehearsal/freeze.json").open("xb") as f: f.write(raw)
PY
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.driver run study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
```

Keep receipts under `.local/study-main-01/units` with their original results. The only interruption procedure is to inspect the incident and call `study.driver resume` with the same digest. Never replace an attempted unit or change the experiment after inspecting results.

## 14 December 2026 UTC • dispatch interruption

The original main launcher exited 143, consistent with SIGTERM. The sender and cause are unknown. No driver or worker process remained at inspection. The first 892 receipts were closed. The next unit, zero-based 892, had an intent at 16:44:40.428752 UTC for Poisson parameter shift, group index 9, `no_gate`. The output directory contained no files. The preceding receipt SHA256 was `7cf786b820bd6c3be40781f7821b0ef74ee02f03d63c034b59a56ec9c3369566`. The intent SHA256 was `da183ba12ddef5a547bc1d6adbf46fa746b0086c8177c682c6821a789750cdb6`.

The identical freeze and prefix were verified before continuation. The driver closed the existing intent with a receipt at 16:45:19.446899 UTC. Its SHA256 was `5e508a2f37a7a37f468cf9892345259418467b6b1bd1923330e1eca67b4f2c3f`. Cold and warm 1–3 are all marked FAILED with no return. There is no field to assess or replay. No measurement was imputed or repeated. The zero process-duration sentinel denotes unavailable worker timing. The elapsed time between first intent and closure must be reported separately from the driver's cumulative accounting, which excludes pauses between invocations.

The following commands inspect, resume and check the incident. Subsequent invocations use the same bounded resume command, each operating on up to 320 fresh workers in order after the previous invocation has ended. The limit controls dispatch only. The driver holds the exclusive lock, verifies the entire sealed prefix and refuses to start any existing unit. No solver configuration, scheduling order, label access or measurement definition changed.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -e
cat .local/study-main-01/units/000892/intent.json
sha256sum .local/study-main-01/units/{000891/receipt.json,000892/intent.json}
find .local/study-main-01/units/000892/worker -mindepth 1
python -B -m study.driver check study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.driver resume study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --maximum 320
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from study.sandbox import read
from study.protocol import sha
root=Path(".local/study-main-01/units")
last=root/"000891"
folder=root/"000892"
following=root/"000893"
intent,record=map(read,[folder/"intent.json",folder/"receipt.json"])
assert record["previous_sha256"]==intent["previous_sha256"]==sha(last/"receipt.json")
assert record["entry"]==intent["entry"] and record["artifacts"]=={}
assert all(r["returned"] is False and r["execution"]=="FAILED" for r in record["rows"])
assert len(record["rows"])==4 and not record["worker_completed"]
assert sha(folder/"receipt.json")==read(following/"intent.json")["previous_sha256"]
print(sha(folder/"receipt.json"),record["completed_utc"])
PY
```

The post-resume check passed. The intent for 893 linked to the missing-unit receipt. Keep the affected group in the pass denominator. Restrict paired measured contrasts to available pairs and suppress its incomplete lifecycle projection.

### Second dispatch interruption

The first 320-worker continuation ended early with status 143. The dispatcher closed another 177 complete workers. After receipt 1069 and an intent at 16:55:22.311737 UTC, unit 1070 had a provider record and cold start only. It belongs to heat ID group index 11 and `cold_correction`. No launcher or worker remained active. The host cgroup reported no OOM or OOM-kill events. The signal source remains unknown. No returned measurement exists for any of the four scheduled attempts.

The original freeze matched. The resume sealed unit 1070 at 16:56:22.296493 UTC with SHA256 `d1a6945c927eacb07563ef3a2e27169270c7ef20bbfa9c39a65a34afff433536` and linked the next intent to that receipt. The provider and cold start hashes were `015b5abf1d9904a2e2183248cdd204e5ba2a817c1dd9415ae172dbf92e94fdb9` and `90df3d13dc52e85ed98848023645389582685c278737af77fb042638c7f1b6a1`. Retain the cold attempt as interrupted and the other three as never reached. All four have FAILED execution with no independent measurement. No retry or model change.

The continuation now limits each invocation to 64 fresh workers with the identical command below. Verify each segment exit and sealed count before continuing. This changes neither the per-worker process and cache policy nor the roster.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -e
sha256sum .local/study-main-01/units/001070/worker/*
sha256sum .local/study-main-01/units/{001069/receipt.json,001070/intent.json}
find .local/study-main-01/units/001070/worker -mindepth 1
python -B -m study.driver check study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.driver resume study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --maximum 64
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from study.sandbox import read
from study.protocol import sha
root=Path(".local/study-main-01/units")
last=root/"001069"
folder=root/"001070"
following=root/"001071"
intent,record=map(read,[folder/"intent.json",folder/"receipt.json"])
assert record["previous_sha256"]==intent["previous_sha256"]==sha(last/"receipt.json")
assert record["entry"]==intent["entry"] and set(record["artifacts"])=={"cold.start","provider.json"}
assert all(r["returned"] is False and r["execution"]=="FAILED" for r in record["rows"])
assert len(record["rows"])==4 and not record["worker_completed"]
assert sha(folder/"receipt.json")==read(following/"intent.json")["previous_sha256"]
print(sha(folder/"receipt.json"),record["completed_utc"])
PY
```

The post-resume check passed. The chain through 1071 was intact.

## 14 December 2026 UTC • local engineering checks

No main observations were scored during these checks. All pilot screen and PDF outputs stayed within the private engineering area. Test commands using CPU 0 ran separately from the active CPU 6 dispatch.

### Report, viewer and audit

The local Chromium executable ran in an isolated namespace with no network. The pilot explorer exercised six populations, 648 paired entries and 96 cost projections at each of 1,280 and 390 CSS pixels. The pilot PDF had 16 pages and five loaded illustrations. Independent layout checks covered all sheets and the PDF page count. The fourth layout also included the earlier spatial and temporal refinement results. Pilot previews 01–04 were retained for revision history. No pilot layout is the development report.

The private field demo used 6 pilot groups, 24 saved fields, 72 frames and 18 interventions. Both widths visited all frames. Interior pixel probes checked the browser's reconstruction of both P1 triangles with separate barycentric solves, exact periodic cell selection and analytic fields. Maximum difference across probe values was 5.56e-16 or less. The second version tightened the x-axis label and made rejected transport attempts explicit. The browser check reports 189 probes at each width, including 9 additional display checks. The dispatch audit verified all 210 pilot attempts. The larger frozen design placed every method in each execution position eight times per population and four times per split stratum. This describes assignments even if an individual worker failed.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.local/study-pilot-01/plot-config"
taskset --cpu-list 0 python -B -m study.export study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --input assessed --output preview-plots-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.explorer study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --preview preview-plots-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-pilot-01/preview-plots-02.html study-browser-01 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.report study-pilot-01 study-paper-pilot-04 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --resources study-resources-02 --preview preview-plots-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-paper-pilot-04/paper.html study-paper-check-pilot-04 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --report
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.fields study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --output preview-fields-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-pilot-01/preview-fields-02/index.html study-field-check-pilot-02 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --fields
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.field_checks -v
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.review_checks -v
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.dispatch_audit study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from study.dispatch_audit import balance
from study.protocol import design
print(balance(*design(False),False))
PY
```

The six field checks, twelve independent audit and kit checks, and nine execution and statistical checks are separate from the core and numerical solver suites.

### Input provenance and available notices

The [development resource record](resources.json) binds 1,380 authorized files and their matching private replicas, 131,385,322 bytes in total. It covers 672 training, validation and calibration fields, three selected model bundles and 21 and 46 links in the respective interim report inventories. It excludes all 768 sealed fields. The first resource scan stopped because the transport metadata did not use the rectangular parameter location. The reader now uses the stored family schema. No data was changed.

The [component record](notices.json) binds the checked notice inventory. Both local prefixes matched all 425 native package records. The verifier checked the original 425 native archives and seven pinned supplementary wheels, 1,379,070,684 bytes. It retained 456 distinct notice blobs. The two preliminary scans found different noarch metadata layouts and two separate internal package streams. The final collector accounts for both. Fourteen components had no notice in the reviewed locations and two lacked a license field. The [review record](../../docs/delivery/review.md) retains these limitations.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.notices study-notices-03
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.resources study-resources-02 --backups
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from study.bundle import scan
from study.protocol import sha
from study.sandbox import read
for key,number in [("resources","02"),("notices","03")]:
    folder=Path(".local",f"study-{key}-{number}")
    source=folder/"summary.json"
    target=Path("research/rehearsal",key+".json")
    record=read(source)
    if key=="resources":
        assert record["file_list_sha256"]==sha(folder/"files.json")
        assert record["fields"]==672 and record["final_label_reads"]==0 and record["backups_checked"]==1380
    else:
        assert record["components_sha256"]==sha(folder/"components.json")
        assert record["script_sha256"]==sha(Path("tools/study/notices.py"))
    body=source.read_bytes()
    scan(str(target),body)
    with target.open("xb") as file:
        file.write(body)
    print(target,sha(target))
PY
```

Resource SHA256 `762a2a5560344f5ee36155ead690446879310997552ec3b7cdf7a596af49c505`. Notice summary SHA256 `0e606ed6e33b2ca17e4d101ff9a029357945cd4f5b45c681d422960b564aa2cd`. The two summary files omit the model, field and package bytes.

### First kit rehearsal

Wheel preview 01 revealed a comparison of unordered metadata entries in order. With that check corrected, the second build used the read-only reconstructed CPU prefix and produced identical bytes twice. It matched all 36 module files and the wheel RECORD. Private archive preview 01 and its detached reader restored 3,174 payload members (148,206,131 bytes). The copied OS, document structure and nine study tests passed. This early snapshot predates the report and the empty-worker restoration check. It cannot certify subsequent versions.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.wheel study-wheel-preview-02 --cpu 0
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.replay study-pilot-01 study-replay-origin-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --wheel .local/study-wheel-preview-02/dist/scientific_solvers-0.1.0.dev0-py3-none-any.whl --prefix .local/t008-reconstruction-01/env --cpu 0 --section origin
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.bundle study-pack-preview-01 --source study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --notices study-notices-03 --wheel study-wheel-preview-02
set -e
base=.local/study-pack-preview-01
echo '4da2b63b297c4a3f072726aac7d5381648742806528ce25db35d662b5a28a459  .local/study-pack-preview-01/unpack_kit.py' | sha256sum -c
taskset --cpu-list 0 python -I -S -B "$base/unpack_kit.py" "$base/scientific-solvers-private.zip" --sha256 10b7323e11baff32d475529daabdbe31ea59d366c564af14cd5b88e8912dd580 --restore .local/study-restore-preview-01
cd .local/study-restore-preview-01
taskset --cpu-list 0 python -B tools/ss-os validate
taskset --cpu-list 0 python -B scripts/check_context.py
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.checks -q
```

Wheel preview SHA256 `12fe0eb925f01ec5140f7d6decc6db5375e1b6b0af04f52cf7160a9425b6031c`. The import origin inside the separate namespace was `/package/scientific_solvers`. PyTorch there was 2.14.1+cpu. The development prefix had 2.14.1+cu132. Both used the CPU. No environment was installed or modified.

### Independent calculation and second restore

Three [interruption tests](../../tools/study/interruption_checks.py) cover dispatch order, two kinds of incomplete workers, denominators, skipped replays and suppressed projections through the last CSV stage. Five more [interval tests](../../tools/study/interval_checks.py) use 64 synthetic groups. They compare two different implementations of the stratified index draw, verify the number of usable draws and the sign of a confidence interval touching zero, and reject both adjacent integers around an exact cost crossing.

The [independent calculation](../../tools/study/crosscheck.py) uses integer offsets within each stratum, sorted order statistics, raw paired differences, stage sums and inequalities at consecutive query counts. An initial run on the pilot agreed on 432 estimates and 648 comparisons. The additional checks for interpretation, non-finite times and unique group identities gave the same result. The pilot has only one case per cell, so it has no estimable sampling intervals. The second verification record had SHA256 `3dbf3ba5fd3598f6de5c6b740a999dc9460360e4a277516337b87976ad8498fe`.


```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.interruption_checks -v
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.crosscheck study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --preview preview-plots-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.interval_checks -v
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.crosscheck study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --preview preview-plots-02 --output crosscheck2
```

The second pilot kit included the interruption, viewer, cost and interval checks. Both the initial extraction and the separate strict directory comparison matched 3,193 members and 148,435,947 bytes in six groups. The restored copy passed the OS validation at 139 events, link checks and all 35 study checks. The simulated worker failure printed by one test is intentional. All files remain private. No official field, recipient, transfer, new environment or client witness is involved.


```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.bundle study-pack-preview-02 --source study-pilot-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --notices study-notices-03 --wheel study-wheel-preview-02
set -e
umask 077
base=.local/study-pack-preview-02
echo 'e3fe0afbb61db9f2e895477e37186a6a8c29830eb93c09ea3dac780f9f950ed8  .local/study-pack-preview-02/unpack_kit.py' | sha256sum -c
taskset --cpu-list 0 python -I -S -B "$base/unpack_kit.py" "$base/scientific-solvers-private.zip" --sha256 315c5d4b21b28e1f2d8d6288f89d72c67ed2e46b1f80fb1975d11684a5dc231d --restore .local/study-restore-preview-02
taskset --cpu-list 0 python -I -S -B "$base/unpack_kit.py" "$base/scientific-solvers-private.zip" --sha256 315c5d4b21b28e1f2d8d6288f89d72c67ed2e46b1f80fb1975d11684a5dc231d --restore .local/study-restore-preview-02 --check-tree
cd .local/study-restore-preview-02
taskset --cpu-list 0 python -B tools/ss-os validate
taskset --cpu-list 0 python -B scripts/check_context.py
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m unittest -q study.checks study.review_checks study.field_checks study.interruption_checks study.interval_checks
```


### Portable review checks

The [requirements review](../../docs/delivery/development-review.md) links twelve requirement rows to their evidence and open dispositions. The standard-library [checker](../../tools/study/review.py) walked the 24 accepted subjects and compared each assignment with the plan. It matched the input freeze and component records both here and against the second pilot copy. For the latter the unmodified copy supplied data for the current review script. It predates the script.

The [reconciliation tests](../../tools/study/reconciliation_checks.py) cover changed assignments, decisions, field identities, missing values, error tolerances and skipped originals. The 42 study checks also include deliberately inconsistent inventory totals, duplicate inventory fields, unauthorized roles, symbolic links, changed file modes and changed requirement membership. The newer standalone reader verified the 3,193 members already restored in the second pilot. The fifth pilot layout check rendered 16 pages and five plots without reported browser exceptions or page overflows. This tests the template only. The development paper uses its own input, replay and render records.


```sh
set -e
PYTHONPATH=tools taskset --cpu-list 0 python -B -S -m study.review --preflight
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.reconciliation_checks -v
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m unittest -q study.checks study.review_checks study.field_checks study.interruption_checks study.interval_checks study.reconciliation_checks
taskset --cpu-list 0 python -I -S -B tools/study/unpack_kit.py .local/study-pack-preview-02/scientific-solvers-private.zip --sha256 315c5d4b21b28e1f2d8d6288f89d72c67ed2e46b1f80fb1975d11684a5dc231d --restore .local/study-restore-preview-02 --check-tree
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.report study-pilot-01 study-paper-pilot-05 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --resources study-resources-02 --preview preview-plots-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-paper-pilot-05/paper.html study-paper-check-pilot-05 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --report
set -e
export PYTHONPATH="$PWD/tools"
cd .local/study-restore-preview-02
taskset --cpu-list 0 python -B -S -m study.review --preflight
```


## 14 December 2026 UTC • closed development run

The first intent at 16:01:25.452636 UTC and the closing record at 21:18:29.944083 UTC span 19,024.491447 s including pauses. The driver reported 18,496.770309 s under its process accounting rule and 786,308,377 bytes of worker outputs and receipts. Both measures fit the recorded caps. The serial process received no replacement for either interrupted unit. Every continuation authenticated the existing prefix. All 80 calls with `--maximum 64` above exited successfully. The first 79 each launched 64 new workers. The last launched the remaining 53. One preliminary invocation had stopped after 892 complete workers and another after 177 more. This accounts for 6,178 completed units and the two interrupted assignments.

The [segment boundary record](segments.json) retains the exit status, cumulative count and returned receipt hash of each completed invocation, transcribed from the launcher outputs. Its SHA256 is `fe18639e45d7da662021368773a09e17066c464781b9ad72bb8b52b3c4328f05`. The tail of the receipt chain is `5188f92646fc6f7dbb640c161fdbef63fb3c981dc3ef4a97c32963d11afaef03`. Each boundary matched both the archived receipt and, where present, its successor intent. The journal [records the closure](../runs/000140.json) independently of SS-OS verification.


```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from study.protocol import sha
from study.sandbox import read
root=Path(".local/study-main-01")
closed=read(root/"completed.json")
data=read(Path("research/rehearsal/segments.json"))
segments=data["segments"]
assert len(segments)==80
assert data["freeze_sha256"]==closed["freeze_sha256"]==sha(root/"freeze.json")
for i,r in enumerate(segments):
    start=1071+64*i
    stop=min(start+64,6180)
    assert r["first"]==start and r["sealed"]==stop and r["exit"]==0
    assert r["attempts"]==min(6144,stop)*4+max(stop-6144,0)
    assert r["head"]==sha(root/"units"/f"{stop-1:06}"/"receipt.json")
    if stop<6180:
        assert r["head"]==read(root/"units"/f"{stop:06}"/"intent.json")["previous_sha256"]
assert segments[-1]["head"]==closed["head_sha256"]
print(sha(Path("research/rehearsal/segments.json")),len(segments),segments[-1])
PY
set -e
tools/ss-os note S25 --reason "Formal S25 remains blocked by absent bilateral written conditions and final access authority. The separate development study closed at 2026-12-14 21:18 UTC with 6180 units and 24612 scheduled attempts. Two interrupted ablations at 892 and 1070 remain failures without replacement. All 80 continuation segments matched their receipts in research/rehearsal/segments.json. Continue the independent assessment, replay, report and private restore under event 136. No official labels, release, transfer or G3 credit."
tools/ss-os validate
tools/ss-os cover G2
```

## 14 December 2026 UTC • independent assessment

The [dispatch audit](dispatch.json) accounted for all 6,180 assignment receipts. It found 24,604 returned timings from 24,612 scheduled queries. The two interrupted ablations account for the difference. Their cost projections stay suppressed. The [assessment](results/assessment.json) recorded 5,986 nominal passes, 156 measured misses and two unverified nominal primaries. The 36 separate interventions matched their expected behavior. Of those, 12 returned complete, passing fields. The [independent integrations](results/independent.json) covered all 6,154 available primary fields and all 96 nominal cells. The largest change in primary error was 2.182e-13 with zero changed grades. The evaluator took 326.823 s and the independent field check 97.024 s.

The [export index](results/index.json) identifies 10 CSV tables, five images, three records, the original observations and the summary. The [statistical cross-check](crosscheck.json) independently recomputed 864 estimates and 1,296 paired metrics over 2,000 draws per population. The largest absolute difference across metrics was 4.55e-13. Exclusive stages balanced to within 1.39e-17 s. Direction counts were 168 lower, 265 higher and 863 inconclusive. The [explorer](../../docs/reports/study-explorer.html) passed all 12 population, 1,296 pairing and 192 query-volume checks at both 390 and 1,280 pixels. The private viewer passed its probes across 38 examples and 464 frames at each width.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.local/study-main-01/plot-config"
python -B -m study.evaluate study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
python -B -m study.statistics study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
python -B -m study.audit study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
python -B -m study.export study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
python -B -m study.explorer study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser docs/reports/study-explorer.html study-browser-main-01 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.dispatch_audit study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
python -B -m study.crosscheck study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.fields study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-main-01/fields/index.html study-field-check-main-01 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --fields
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from study.bundle import scan
from study.protocol import sha
from study.sandbox import read
files={"dispatch":"study-main-01/dispatch.json","crosscheck":"study-main-01/crosscheck.json"}
for filename, original in files.items():
    src=Path('.local',original)
    dst=Path('research/rehearsal',filename+'.json')
    data=read(src)
    assert data['freeze_sha256']=='9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704' and data['scope'] in ('development','independent development rehearsal')
    raw=src.read_bytes()
    scan(str(dst),raw)
    with dst.open('xb') as f:
        f.write(raw)
    print(dst, sha(dst))
PY
```

### Descriptive follow-up

After seeing the primary results, [supplement.py](../../tools/study/supplement.py) paired actions on the same neural misses, described warm-position effects and substituted the paired mean time interval endpoints at fixed one-time premium. These [exploratory findings](diagnostics.json) leave the frozen policy and primary analysis unchanged. Of 156 neural misses, 152 corresponded to hybrid corrections. The four remaining direct passes used different, flux-filtered transport fields. The heat ID crossover is sensitive to the estimated online saving. Warm position effects were especially visible for Poisson. The identity check passed on regeneration and all 18 review regression tests passed.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.supplement study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
set -e
export RAYON_NUM_THREADS=1
taskset --cpu-list 0 ruff format tools/study/review.py tools/study/review_checks.py
taskset --cpu-list 0 ruff check --fix tools/study/review.py tools/study/review_checks.py
taskset --cpu-list 0 python -m mypy --strict src tools/study
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m unittest -q study.review_checks
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.supplement study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --check
```

### Preliminary complete replay in the restored pilot

Each block starts at the original project root. The prior second pilot copy supplied the wheel and all development inputs. The reconciliation utility came from the current source tree. The existing CPU prefix ran the test suite, examples, demonstration, regenerations and 66 available pilot primaries in 212.12 s cumulative. The CPU test totals were 183 core and 83 numerical passes, with one CUDA-only check skipped. The pilot record was `fab118acc26bfbdc20af96de67a0f67c26e09c182db8a772aaa1d7a054c27267`. Reconciliation of 48 cells found zero aggregate difference and no skips. This trial uses only the six integration groups.

```sh
set -e
umask 077
cpu_prefix="$PWD/.local/t008-reconstruction-01/env"
cd .local/study-restore-preview-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.replay study-pilot-01 study-replay-preview-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --wheel wheel/scientific_solvers-0.1.0.dev0-py3-none-any.whl --prefix "$cpu_prefix" --cpu 6 --full
```


```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/tools"
cd .local/study-restore-preview-02
python -B -m study.reconcile study-pilot-01 study-replay-preview-01 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0
```

## 14 December 2026 UTC • independent CPU reproduction and report

The local wheel build and rebuild gave 104,542 identical bytes with SHA256 `f8097e90c04dad804af2873545f83fb0efbee20ee1901c1ba3689df4c341742d`. The [existing CPU environment](../../docs/development/reconstruction.md) verified all 36 modules in the extracted payload. No installation or dependency change took place. All commands below returned 0 except the explicitly described initial layout inspection. The [reproduction report](../../docs/reports/reproduction.md) documents the test counts, one hardware skip, twelve examples, recovery exercise, 672 regenerated references, model probes, discrepancy register and tolerance checks.

The [complete replay](reproduction.json) took 545.08 s. It covered all 6,142 returned nominal primaries and 36 interventions. The 6,154 available fields matched byte for byte and all decisions agreed. The two missing original primaries were skipped under the protocol. All [96 reconstructed cells](reconciliation.json) reconciled to within 2.221e-16 for the four error statistics. The replay retained every measured miss.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.wheel study-wheel-main-01 --cpu 0
set -e
umask 077
cpu_prefix="$PWD/.local/t008-reconstruction-01/env"
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.replay study-main-01 study-replay-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --wheel .local/study-wheel-main-01/dist/scientific_solvers-0.1.0.dev0-py3-none-any.whl --prefix "$cpu_prefix" --cpu 6 --full
python -B -m study.reconcile study-main-01 study-replay-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from study.bundle import scan
from study.protocol import sha
from study.sandbox import read
files={"reproduction":"study-replay-main-01/replay.json","reconciliation":"study-replay-main-01/reconciliation.json"}
for filename, original in files.items():
    src=Path('.local',original)
    dst=Path('research/rehearsal',filename+'.json')
    data=read(src)
    assert data['freeze_sha256']=='9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704' and data['scope'] in ('development','independent development rehearsal')
    raw=src.read_bytes()
    scan(str(dst),raw)
    with dst.open('xb') as f:
        f.write(raw)
    print(dst, sha(dst))
PY
```

### English report and interactive review

The sixth pilot text generation returned 0. The first full draft matched all 48 primary rows. Its browser inspection returned 1 because page 14 had 32 px at the foot versus a required 33. The check stopped before PDF creation. The second version tightened the cost explanation and adjusted the figure width. All 16 browser renderings were inspected. The third clarified the fixed transforms, checkpoint and timing definitions and transport workload. All 16 pages had at least 13 px free before the footer and a 38 px footer margin. The browser reported zero overflow and all five images. A separate local comparison decoded the printed character maps and matched the typeset text on each page after normalization and removal of spacing and list markers. The final [report](../../docs/reports/final-research.md) and [PDF](../../docs/reports/final-research.pdf) match the [presentation inventory](presentation.json).

The following are the layout calls in order. The first full inspection failed as recorded above. The later commands used separate destinations. Early visual drafts were retained under the private root. The final generation, pre-binding comparison, binding and 19 review regression checks returned 0. The pre-binding comparison reads only the new draft path in place of its future location. The standard review later checks the actual bound files directly.

```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.report study-pilot-01 study-paper-pilot-06 --digest 1355b6823250f4dcb199c22ba366aaa90998dc6d1853a97a39e6d4a23bf5d7f0 --resources study-resources-02 --preview preview-plots-02
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.report study-main-01 study-paper-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --resources study-resources-02 --replay study-replay-main-01
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-paper-main-01/paper.html study-paper-check-main-01 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --report
```


```sh
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from unittest.mock import patch
from study.review import _comparison_tables
import json
root = Path.cwd()
cells = json.loads((root/"research/rehearsal/reconciliation.json").read_bytes())["cells"]
old = Path.read_text
def reroute(p, *args, **kwargs):
    if p.name == "final-research.md":
        p = root/".local/study-paper-main-01/paper.md"
    return old(p,*args,**kwargs)
with patch.object(Path, "read_text", reroute):
    print(_comparison_tables(root, cells))
PY
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.report study-main-01 study-paper-main-02 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --resources study-resources-02 --replay study-replay-main-01
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-paper-main-02/paper.html study-paper-check-main-02 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --report
```

The final PDF inspection covered 31,023 normalized characters and 20 font maps. The second draft used the same comparison and preview procedure with the suffix `main-02`.

```sh
set -e
export RAYON_NUM_THREADS=1
taskset --cpu-list 0 ruff format tools/study/report.py
taskset --cpu-list 0 ruff check --fix tools/study/report.py
taskset --cpu-list 0 python -m mypy --strict src tools/study
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.report study-main-01 study-paper-main-03 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --resources study-resources-02 --replay study-replay-main-01
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-paper-main-03/paper.html study-paper-check-main-03 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --report
taskset --cpu-list 0 python -I -S -B - <<'PY'
from pathlib import Path
import re,zlib
p=Path('.local/study-paper-check-main-03/research-report.pdf')
b=p.read_bytes()
objects={int(i):s for i,s in re.findall(rb'(?ms)^(\d+) 0 obj\s*(.*?)endobj',b)}
def stream(i):
    obj=objects[i]
    data=obj.partition(b'stream\n')[2]
    return zlib.decompress(data) if b'/FlateDecode' in obj else data.split(b'endstream')[0]
from html import unescape
from unicodedata import normalize
paper=Path('.local/study-paper-main-03/paper.html')
html=re.findall(r'(?s)<section\b[^>]*>(.*?)</section>',paper.read_text())
assert len(html)==16
fonts={}
width={}
for i,o in objects.items():
    if not (m:=re.search(rb'/ToUnicode (\d+) 0 R',o)):continue
    code=stream(int(m[1]))
    width[i]=len(re.search(rb'begincodespacerange\s+<([0-9A-F]+)>', code)[1])
    table={}
    for group in re.findall(rb'(?s)beginbfchar(.*?)endbfchar',code):
        for a,bv in re.findall(rb'<(\w+)> <(\w+)>',group):
            table[int(a,16)]=bytes.fromhex(bv.decode()).decode('utf-16be')
    for group in re.findall(rb'(?s)beginbfrange(.*?)endbfrange',code):
        for a,end,bv in re.findall(rb'<(\w+)> <(\w+)> <(\w+)>',group):
            for j in range(int(a,16),int(end,16)+1):
                table[j]=chr(int(bv,16)+j-int(a,16))
    fonts[i]=table
pages=[stream(int(re.search(rb'/Contents (\d+) 0 R',o)[1])) for o in objects.values() if b"/Type /Page\n" in o]
assert len(pages)==16 and len(re.findall(rb'/Subtype\s*/Image\b',b))==5
assert b'/JavaScript' not in b and b'/Launch' not in b
def comparable(s):
    return ''.join(normalize('NFKC',s).split()).replace('•','')
n=0
for page,(data,part) in enumerate(zip(pages,html,strict=True),start=1):
    assert b'TJ' not in data
    text=[]
    for f,h in re.findall(rb'/F(\d+) [0-9.]+ Tf|<([0-9A-F]+)> Tj',data):
        if f:
            k=int(f)
        else:
            assert len(h)%width[k]==0
            text.extend(fonts[k][int(h[j:j+width[k]],16)] for j in range(0,len(h),width[k]))
    before=comparable(unescape(re.sub(r'<[^>]+>','',part)))
    after=comparable(''.join(text))
    n+=len(after)
    assert after==before, (page,len(before),len(after))
print(len(pages),len(fonts),n)
PY
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from unittest.mock import patch
from study.review import _comparison_tables
import json
root = Path.cwd()
cells = json.loads((root/"research/rehearsal/reconciliation.json").read_bytes())["cells"]
old = Path.read_text
def reroute(p, *args, **kwargs):
    if p.name == "final-research.md":
        p = root/".local/study-paper-main-03/paper.md"
    return old(p,*args,**kwargs)
with patch.object(Path, "read_text", reroute):
    print(_comparison_tables(root, cells))
PY
```


```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.report study-main-01 study-paper-main-03 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --resources study-resources-02 --replay study-replay-main-01 --bind study-paper-check-main-03
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from study.bundle import scan
from study.protocol import sha
from study.sandbox import read
def checked(folder):
    base=Path(".local",folder)
    check=read(base/"inspection.json")
    assert not check["exceptions"]
    for k,v in check.items():
        if k.endswith((".png",".pdf")):
            assert sha(base/k)==v["sha256"]
    return check
summary={
    "report":read(Path(".local/study-paper-main-03/manifest.json")),
    "render":checked("study-paper-check-main-03"),
    "explorer":checked("study-browser-main-01"),
    "fields":read(Path(".local/study-main-01/fields/manifest.json")),
    "viewer":checked("study-field-check-main-01"),
    "other_sources":{key:sha(Path("tools/study",key)) for key in ("fields_check.js","explorer.py","explorer.html","explorer.js")},
}
dst=Path("research/rehearsal/presentation.json")
assert summary["report"]["markdown_sha256"]==sha(Path("docs/reports/final-research.md"))
assert summary["render"]["research-report.pdf"]["sha256"]==sha(Path("docs/reports/final-research.pdf"))
assert summary["fields"]["page_sha256"]==sha(Path(".local/study-main-01/fields/index.html"))
scan(str(dst),ds.encode(summary))
ds.write_json(dst,summary)
print(dst,sha(dst))
PY
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest -q study.review_checks
```

## 14 December 2026 UTC • internal engineering review

The [requirements review](../../docs/delivery/development-review.md) links all twelve requirement rows and twenty-four reviewed packages to their actual evidence. The [study index](review.json) has SHA256 `4194c7d9cfd492df882e82cb6d47ef8923c5e23623ca450d7528b8c19fb9bc28`. Formal prerequisites and the two skipped comparison records remain visible. Codex reviewed the study, methods, refinement evidence, calibration, report figures, component exceptions and private kit procedure. The [deviation register](../../docs/delivery/review.md) remains open for external facts. The following commands returned 0.

The source environment passed 183 core and 84 numerical tests, 14 OS tests and 46 study checks. The study interruption fixture deliberately prints an execution with four failures. Ruff, configured mypy, strict study and OS checks, JavaScript syntax, links, Git whitespace and G2 checks passed. The second check repeated the study tools and evidence checks after assigning the follow-up script to deliverable F. The pre-pack scan covered the eligible sources, notices, wheel and permitted training and data files. Separate encrypted storage or any external right to transmit is outside this check.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage2_review.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage2_review.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
tools/ss-os cover G2
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m unittest -q study.checks study.review_checks study.field_checks study.interruption_checks study.interval_checks study.reconciliation_checks
ruff format --check tools/study/*.py
ruff check tools/study/*.py
python -m mypy --strict src tools/study
node --check tools/study/explorer.js
node --check tools/study/fields.js
node --check tools/study/fields_check.js
PYTHONPATH=tools python -S -B -m study.review --preflight
PYTHONPATH=tools python -S -B -c "from study.review import record; from pathlib import Path; print(record(Path.cwd())['audit'])"
PYTHONPATH=scripts taskset --cpu-list 0 python -S -B - <<'PY'
from pathlib import Path
from urllib.parse import urlparse,unquote
from check_context import prose_only
import re
links=0
fragments=0
problems=[]
for doc in map(Path,['README.md','docs/README.md','docs/delivery/local-replay.md','docs/delivery/review.md','docs/delivery/development-review.md','docs/development/rehearsal-protocol.md','research/rehearsal/README.md','docs/reports/final-research.md','docs/reports/reproduction.md','docs/delivery/restoration.md']):
    if not doc.is_file(): continue
    for s in re.findall(r'\[[^\]\n]+\]\(([^\s)]+)\)',prose_only(doc.read_text())):
        dest=urlparse(s)
        if dest.scheme: continue
        links+=1
        file=(doc.parent/unquote(dest.path)).resolve() if dest.path else doc.resolve()
        if not file.is_relative_to(Path.cwd()) or not file.exists():
            problems.append([str(doc),s])
        elif dest.fragment:
            fragments+=1
            targets={re.sub(r'[^\w -]','',title.lower()).replace(' ','-') for title in re.findall(r'^#+ (.+)$',prose_only(file.read_text()),re.M)}
            if unquote(dest.fragment) not in targets: problems.append([str(doc),s,sorted(targets)[:5]])
print('Links',links,'anchors',fragments,'issues',len(problems))
for issue in problems: print(issue)
assert not problems
PY
```


```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from collections import Counter
import subprocess
from study.bundle import _checkout, _notices, _wheel, _resources, scan
base=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
summary=Counter()
for items in (_checkout(base), _wheel(Path(".local/study-wheel-main-01")), _notices(Path(".local/study-notices-03")), _resources()):
    for name,p,role,origin,digest in items:
        scan(name, p.read_bytes())
        summary[role]+=1
print(base, summary)
PY
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m unittest -q study.checks study.review_checks study.field_checks study.interruption_checks study.interval_checks study.reconciliation_checks
ruff format --check tools/study/*.py
ruff check tools/study/*.py
python -m mypy --strict src tools/study
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
tools/ss-os cover G2
PYTHONPATH=tools python -S -B -c "from study.review import record; from pathlib import Path; print(record(Path.cwd())['audit'])"
```

The second study check ended by repeating the same local link and anchor script as the first block. The following commands bound the result and left [event 141](../runs/000141.json) as the pre-archive handoff.

```sh
set -e
PYTHONPATH=tools python -S -B -m study.review --bind
PYTHONPATH=tools python -S -B -m study.review
set -e
tools/ss-os note S25 --reason "Formal S25 remains blocked by missing bilateral written conditions and final access authority. No reserved labels were opened and no formal G3 credit is claimed. Private development results and the 16-page English report are linked in docs/delivery/development-review.md. Numerical replay matched all 6154 returned fields in 6178 queries including interventions. Units 892 and 1070 remain skipped. The 12-requirement study review is bound in research/rehearsal/review.json. Continue only local kit, separate restore, reproduction and documentation checks under event 136. No transfer or external action."
tools/ss-os validate
tools/ss-os cover G2
PYTHONPATH=tools python -S -B -m study.review
```

Archive checks use a separate record to avoid a self-referential digest. Use the actual archive fingerprint and independently retained reader digest with the [local guide](../../docs/delivery/local-replay.md). A kit is valid only for its recorded working-tree snapshot, even when later handoff records exist.

## 14 December 2026 UTC • archive and exact restoration

The originating workspace retained the private, unencrypted, six-part archive at `.local/study-pack-main-01/scientific-solvers-private.zip`. Its source is the snapshot through [event 141](../runs/000141.json). Archive SHA256 `a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952` and reader SHA256 `9109d1aa747e0d23665bbf9dbb9bd7995e39af3478fcc5bb9474b4a1782206af` were verified before use. The [archive procedure](../../tools/study/bundle.py) checked the original evidence chain, input files, permissions and screened text. The standalone reader verified every entry including the inventory. No external transfer, signing, environment change or remote execution took place.

The archive contained 100,869 payload files and the embedded inventory. The reader rebuilt the originally empty worker directory for unit 892 and retained the partial record for 1070. Both initial checks returned `copy_verified=true`. The separately restored workspace passed SS-OS verification, G2, the context check, all 46 study checks and the twelve-requirement evidence comparison. A later archive-only read without a destination returned the expected `copy_verified=false`. All commands in this section returned 0. Start each block in the original project root.

```sh
set -e
umask 077
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.bundle study-pack-main-01 --source study-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --notices study-notices-03 --wheel study-wheel-main-01
```


```sh
set -e
umask 077
base=.local/study-pack-main-01
echo 'a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952  .local/study-pack-main-01/scientific-solvers-private.zip' | sha256sum --check
echo '9109d1aa747e0d23665bbf9dbb9bd7995e39af3478fcc5bb9474b4a1782206af  .local/study-pack-main-01/unpack_kit.py' | sha256sum -c
taskset --cpu-list 0 python -I -S -B "$base/unpack_kit.py" "$base/scientific-solvers-private.zip" --sha256 a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952 --restore .local/study-restore-main-01
taskset --cpu-list 0 python -I -S -B "$base/unpack_kit.py" "$base/scientific-solvers-private.zip" --sha256 a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952 --restore .local/study-restore-main-01 --check-tree
cd .local/study-restore-main-01
taskset --cpu-list 0 python -B tools/ss-os validate
taskset --cpu-list 0 python -B scripts/check_context.py
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m unittest -q study.checks study.review_checks study.field_checks study.interruption_checks study.interval_checks study.reconciliation_checks
PYTHONPATH=tools python -S -B -m study.review
python -B tools/ss-os cover G2
```


```sh
set -e
cd .local/study-pack-main-01
READER_SHA256=9109d1aa747e0d23665bbf9dbb9bd7995e39af3478fcc5bb9474b4a1782206af
KIT_SHA256=a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952
printf '%s  %s\n' "$READER_SHA256" unpack_kit.py | sha256sum --check
printf '%s  %s\n' "$KIT_SHA256" scientific-solvers-private.zip | sha256sum --check
python -I -S -B unpack_kit.py scientific-solvers-private.zip --sha256 "$KIT_SHA256"
```

The [next handoff](../runs/000142.json) preserved formal status and recorded a separate budget for the user-guide checks and an exploratory timing diagnostic. The original measurements, cold and warm repeats, model, solver, thresholds and private archive remain unchanged.

```sh
set -e
tools/ss-os note S25 --reason "Formal S25 still blocked by absent bilateral conditions and final access authority. The event 141 private snapshot restored with 100869 verified payload files. Continue the separate replay and table regeneration. Follow up only the observed Poisson warm timing pattern after archive closure. Reserve up to 15 serial CPU minutes and 1 GiB for 40 additional local workers on four S23 integration fixtures, paired with and without passive collection timestamps, plus the documented source examples. Never rerun or replace any study unit, retune, alter collection settings, open reserved labels, transfer material or award G3 credit. Keep this exploratory check outside the archived experiment and its comparisons."
tools/ss-os validate
PYTHONPATH=tools python -S -B -m study.review
```

### Viewing the copy offline

The restored explorer and field viewer passed the same interaction probes at 390 and 1,280 pixels. All ten screenshots were byte-identical to their pre-pack counterparts. The results bind the two local HTML files, the existing browser build and all numeric checks.

```sh
set -e
umask 077
cd .local/study-restore-main-01
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser docs/reports/study-explorer.html study-browser-restored-01 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m study.browser .local/study-main-01/fields/index.html study-field-check-main-02 --browser "$HOME/.cache/ms-playwright/chromium_headless_shell-1248/chrome-headless-shell-linux64"/chrome-headless-shell --fields
python -B - <<'PY'
from pathlib import Path
from study.sandbox import read
from study.protocol import sha
checks=read(Path("research/rehearsal/presentation.json"))
for name,key in [("study-browser-restored-01","explorer"),("study-field-check-main-02","viewer")]:
    folder=Path(".local",name)
    info=read(folder/"inspection.json")
    assert info["document_sha256"]==checks[key]["document_sha256"] and not info["exceptions"]
    assert all(info[w]==checks[key][w] for w in ("390","1280"))
    images=[k for k in info if k.endswith(".png")]
    assert all(sha(folder/f)==info[f]["sha256"] for f in images)
    print(key,"passes",sha(folder/"inspection.json"),"equal screenshots",sum(info[f]==checks[key][f] for f in images),len(images))
PY
```

### Numerical replay from the actual archive

The same-host CPU prefix ran the restored wheel with the restored test, example, model and data files. Total time was 566.87 s. The restored suite passed 183 core and 83 numerical checks with the CUDA-only test skipped. Verification found zero outstanding numerical discrepancies in 6,178 replayed outcomes and 6,154 byte-identical complete fields. The two missing ablation primaries stayed skipped. The maximum absolute difference in an error statistic was 2.22045e-16. The replay, cell reconciliation and per-record difference digests are shown in the copy record. No measurement supplied by the replica changes an original timing.

```sh
set -e
umask 077
cpu_prefix="$PWD/.local/t008-reconstruction-01/env"
cd .local/study-restore-main-01
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m study.replay study-main-01 study-replay-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704 --wheel wheel/scientific_solvers-0.1.0.dev0-py3-none-any.whl --prefix "$cpu_prefix" --cpu 6 --full
python -B -m study.reconcile study-main-01 study-replay-main-01 --digest 9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
```

A separate check comparing the two replay ledgers initially returned 1. Its use of the object-only JSON reader for `examples.json` stopped at the first array. `references.json` also contains an array. This was an error in the following ad hoc comparison. Both complete replay records and their separate reconciliations had already passed. For the two stage files we changed `read(after/(key+".json"))` and its counterpart for `before` to the strict decoder on file bytes. The corrected check below returned 0 using the existing immutable files. It matched every ordered row except elapsed time. The 96 cell summaries, demonstration signature, field and scalar differences, status counts, environment and wheel identities agreed.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from collections import Counter
import json
from scientific_solvers import dataset as ds
from study.sandbox import read
from study.protocol import sha
kit=Path(".local/study-restore-main-01")
before=Path(".local/study-replay-main-01")
after=kit/".local/study-replay-main-01"
b=read(before/"replay.json")
a=read(after/"replay.json")
for key in ("freeze_sha256","wheel_sha256","environment","scripts","scope","full","resources"):
    assert a[key]==b[key], key
for key in ("client_witness","approval"):
    assert a[key] is b[key] is None
assert not a["unresolved"] and not b["unresolved"] and not a["official_labels"]
for key in ("tests","examples","demo","references","matrix"):
    assert ds.decode((after/(key+".json")).read_bytes())==a[key]
    assert ds.decode((before/(key+".json")).read_bytes())==b[key]
for k,t in a["tests"].items():
    assert t["exit_code"]==0 and t["result"].split(" in ")[0]==b["tests"][k]["result"].split(" in ")[0]
def omit(row,*keys):
    return {k:v for k,v in row.items() if k not in keys}
for x,y in zip(a["examples"],b["examples"],strict=True):
    assert omit(x,"process","sha256")==omit(y,"process","sha256")
assert {k:a["demo"][k] for k in ("attempts","exhausted","successes","signature_sha256")}=={k:b["demo"][k] for k in ("attempts","exhausted","successes","signature_sha256")}
for x,y in zip(a["references"],b["references"],strict=True):
    assert omit(x,"regeneration","reload")==omit(y,"regeneration","reload")
for run,r in [(before,b),(after,a)]:
    assert sha(run/"differences.jsonl")==r["matrix"]["differences_sha256"]
    assert sha(run/"replay.json")==read(run/"reconciliation.json")["replay_sha256"]
assert omit(a["matrix"],"differences_sha256","batches","median_seconds_by_cell")==omit(b["matrix"],"differences_sha256","batches","median_seconds_by_cell")
rec=[read(r/"reconciliation.json") for r in (before,after)]
assert omit(rec[0],"differences_sha256","replay_sha256")==omit(rec[1],"differences_sha256","replay_sha256")
counts=Counter()
with (before/"differences.jsonl").open() as f, (after/"differences.jsonl").open() as g:
    for i,(l,r) in enumerate(zip(f,g,strict=True)):
        x,y=json.loads(l),json.loads(r)
        assert i==x["unit"]==y["unit"]
        assert omit(x,"seconds")==omit(y,"seconds")
        counts[x.get("comparison","COMPARED")]+=1
print(counts)
assert counts=={"COMPARED":6178,"SKIPPED":2}
print("Verified",len(rec[1]["cells"]),"cells",a["matrix"]["byte_identical_fields"],"identical fields")
print("Kit replay",sha(after/"replay.json"),"seconds",a["seconds"])
print("Kit differences",sha(after/"differences.jsonl"))
print("Kit reconciliation",sha(after/"reconciliation.json"))
print("Kit tests", {k:t["result"] for k,t in a["tests"].items()})
PY
```

### Source usage from the guide

The commands below use the development interpreter with the restored sources. All 12 command-line field hashes, actions and statuses matched the CPU-prefix wheel replay. The documented Python heat example accepted its trajectory with a primary error of 0.20818%. The custom negative-velocity transport case on a longer period used CORRECT then ACCEPT and reached 0.36952% primary error. Field measurement was external to the queries. These examples verify usage only. Neither contributes a new sample to the study.

```sh
set -e
umask 077
cd .local/study-restore-main-01
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
out=.local/source-examples-01
mkdir -m 700 "$out"
export XDG_CACHE_HOME="$PWD/$out/cache"
for family in poisson heat transport; do
    taskset --cpu-list 6 python -B examples/solve.py "$family" classical >"$out/$family-classical.json"
    for route in neural corrected hybrid; do
        taskset --cpu-list 6 python -B examples/solve.py "$family" "$route" \
            --weights ".local/s11-$family-01/selected.pt" >"$out/$family-$route.json"
    done
done
mkdir -m 700 .local/example-query
taskset --cpu-list 6 python -B examples/solve.py transport hybrid \
    --parameters '{"A":1.0,"beta":0.1,"L":1.4,"phase":0.125,"gamma":0.0,"c":-1.0}' \
    --weights .local/s11-transport-01/selected.pt \
    --output .local/example-query/transport.json >"$out/transport-shift.json"
taskset --cpu-list 6 python -B - <<'PY'
from pathlib import Path
from scientific_solvers.benchmark import load_operator, run_case
from scientific_solvers import dataset as ds
p = dict(A=1.0, beta=-0.1, L=1.0, kappa=0.05, b=0.0)
op = load_operator(
    "heat",
    Path(".local/s11-heat-01/selected.pt"),
    contracts=Path("research/contracts"),
)
result = run_case("heat", p, "hybrid", op)
print(result["execution"]["status"], result["wall_seconds"])
print(result["execution"]["details"]["actions"])
ds.write_json(Path(".local/example-query/heat.json"),{"parameters":p,"query":result})
PY
taskset --cpu-list 6 python -B - <<'PY'
from pathlib import Path
import json
from scientific_solvers import dataset as ds
from scientific_solvers.physical_metrics import measure_physical
out=Path(".local/source-examples-01")
def read(p):
    return json.loads(p.read_bytes())
records=read(Path(".local/study-replay-main-01/examples.json"))
assert len(records)==12
for record in records:
    family=record["family"]
    method=record["method"]
    actual=read(out/(family+"-"+method+".json"))
    assert actual["field_sha256"]==record["sha256"]
    assert [a["action"] for a in actual["actions"]]==record["actions"]
    for key in ("execution","runtime","family","method"):
        assert actual[key]==record[key]
    assert actual["reference"]=="UNVERIFIED" and actual["field_saved"] is False
print(len(records),"public source CLI examples matched the CPU wheel replay")
for family in ("transport","heat"):
    saved=read(Path(".local/example-query")/(family+".json"))
    query=saved["query"]
    assert query["execution"]["status"]=="SUCCESS"
    actions=[a["action"] for a in query["execution"]["details"]["actions"]]
    measured=measure_physical(family,saved["parameters"],query["field"])
    digest=ds.digest(ds.encode(query["field"]))
    expected=read(out/("transport-shift.json" if family=="transport" else "heat-hybrid.json"))
    assert digest==expected["field_sha256"]
    assert measured["primary"]<=(0.10 if family=="transport" else 0.05)
    assert actions==(["CORRECT","ACCEPT"] if family=="transport" else ["ACCEPT"])
    print(family,actions,measured["primary"],digest)
PY
```

## 14 December 2026 UTC • separate timing investigation

[Event 142](../runs/000142.json) limits the work to four previously used integration fixtures, 40 workers, 15 minutes and 1 GiB. See the [interpretation](../../docs/reports/poisson-timing.md) and [machine record](poisson-clock.json). The original observations remain unchanged. The following descriptive query motivated the check. The program uses unrounded medians.

```sh
taskset --cpu-list 0 python -B - <<'PY'
from collections import defaultdict, Counter
from statistics import median
import json
from pathlib import Path
src=Path(".local/study-main-01/assessment/observations.jsonl")
rows=defaultdict(list)
for s in src.open():
    r=json.loads(s)
    if r["intervention"] is not None or r["family"]!="poisson":continue
    unit=[r["repeats"][f"warm-{i}"] for i in [1,2,3]]
    if all(t["returned"] for t in unit):
        rows[r["profile"],r["method"]].append(unit)
for (profile,method),values in rows.items():
    if profile not in ("id","ood_parameter") and method!="hybrid": continue
    med=[round(median(t[i]["seconds"]*1000 for t in values),2) for i in range(3)]
    m=max(range(3),key=med.__getitem__)
    longest=sum(t[m]["seconds"]==max(r["seconds"] for r in t) for t in values)
    gaps={key:median((t[m]["stages"].get(key,0)-median([r["stages"].get(key,0) for i,r in enumerate(t) if i!=m]))*1000 for t in values) for key in values[0][m]["stages"]}
    lead=max(gaps,key=gaps.get)
    print(profile,method,len(values),med,longest,lead,round(gaps[lead],2))
PY
```

The first format and lint pass exited 1 on import order. The second fixed that order and exited 1 on a missing local type annotation. After declaring the interval type explicitly, the original check passed. The two preflights checked marker bounds and missing, unordered, nonfinite or overlapping events. They verified the original 20 cells and the 20 proposed pairs. A separate pilot worker verified rejection of a wrong method, a missing observer and bad execution timing.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1
taskset --cpu-list 0 ruff format scripts/inspect_poisson_repeats.py
taskset --cpu-list 0 ruff check scripts/inspect_poisson_repeats.py
taskset --cpu-list 0 python -m mypy --strict src tools/study scripts/inspect_poisson_repeats.py
```

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1
taskset --cpu-list 0 ruff format scripts/inspect_poisson_repeats.py
taskset --cpu-list 0 ruff check --fix scripts/inspect_poisson_repeats.py
taskset --cpu-list 0 python -m mypy --strict src tools/study scripts/inspect_poisson_repeats.py
```

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export RAYON_NUM_THREADS=1
taskset --cpu-list 0 ruff format scripts/inspect_poisson_repeats.py
taskset --cpu-list 0 ruff check scripts/inspect_poisson_repeats.py
taskset --cpu-list 0 python -m mypy --strict src tools/study scripts/inspect_poisson_repeats.py
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from scripts.inspect_poisson_repeats import (
    ARCHIVE, FREEZE, ROUTES, WATCH, assignments, intervals, overlap, verify, warm_positions
)
compile(WATCH, "<timing observer>", "exec")
verify(ARCHIVE, FREEZE)
assert intervals([])==[]
assert intervals([["start",1],["stop",2]])==[(1,2)]
for events in (
    [["start",1]], [["stop",1],["start",2]], [["start",2],["stop",2]],
    [["start",1],["stop",5],["start",4],["stop",6]],
    [["start",1],["stop",float('nan')]]
):
    try:
        intervals(events)
    except ValueError:
        continue
    raise AssertionError(events)
assert overlap([],1,2,1)==[0,0]
assert overlap([(0,3)],1,2,0.875)==[875,875]
assert overlap([(0,1.25),(1.5,2.25)],1,2,0.875)==[625,750]
assert overlap([(0,1.125)],1,2,0.75)==[0,125]
for t in (0,-1,1.125):
    try:
        overlap([],1,2,t)
    except ValueError:
        continue
    raise AssertionError(t)
groups=[(g["group_id"],m) for g,m,_ in assignments("integration") if
    g["benchmark"]=="poisson" and g["profile"] in ("id","ood_parameter") and m in ROUTES]
assert len(groups)==len(set(groups))==20 and len(set(k for k,m in groups))==4
print("Clock preflight passed. Original Poisson cells",len(warm_positions()))
PY
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from scripts.inspect_poisson_repeats import process, intervals
from scientific_solvers.development import groups
from pathlib import Path
from unittest.mock import patch
from study.sandbox import read
g=groups("integration")[0]
path=Path(".local/study-pilot-01/units/000003/worker")
item=process(path,g,"hybrid",False)
assert item["signature"]["actions"]==["ACCEPT"] and item["generation_two_overlap_ms"] is None
for method,watched in [("classical",False),("hybrid",True)]:
    try:
        process(path,g,method,watched)
    except ValueError as exc:
        print("Rejected",str(exc))
    else:
        raise AssertionError("Invalid probe accepted")
def altered(p):
    original=read(p)
    if p.name=="warm-3.start":
        return {"at":1e12}
    return original
with patch("scripts.inspect_poisson_repeats.read",altered):
    try:
        process(path,g,"hybrid",False)
    except ValueError as exc:
        assert "execution time" in str(exc)
    else:
        raise AssertionError("Invalid clock accepted")
print("Existing pilot, identity, missing observer and bad times checked")
PY
```

The 40 workers ran serially. All paired signatures and repeated measurements passed the identity and completion checks. The command with no execution flag derived the original summary one more time. The plan was written in the new directory before launch. The worker files totaled 3,147,493 bytes. The local and portable record SHA256 was `41265ae2b930ce154594fb911c4b0113347603f77b82407307745278f6bdd08a`.

```sh
set -e
umask 077
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
timeout 900s python -B scripts/inspect_poisson_repeats.py study-poisson-clock-01 --run
python -B scripts/inspect_poisson_repeats.py study-poisson-clock-01
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from statistics import median
from collections import Counter
import json
s=json.loads(Path(".local/study-poisson-clock-01/summary.json").read_bytes())
data=[]
for row in s["pairs"]:
    a,b=row["plain"],row["watched"]
    plain=a["ms"][1:]
    marked=b["ms"][1:]
    intervals=b["generation_two_overlap_ms"][1:]
    position=marked.index(max(marked))
    baseline=plain.index(max(plain))
    excess=marked[position]-median([x for j,x in enumerate(marked) if j!=position])
    hits=sum(x[0]>0 for x in intervals)
    original=s["original"][row["profile"]+"/"+row["method"]]["slowest_position"]
    info=(row["profile"],row["method"],original,baseline+1,position+1,hits,
        round(excess,3),[round(x,3) for x in intervals[position]])
    print(*info)
    if row["method"] in ("hybrid","cold_correction","corrected"):
        data.append((baseline+1==original,position+1==original,hits,intervals[position],excess))
print("Settings",Counter(str(p["watched"]["threshold"]) for p in s["pairs"]))
print("Matches to original position",sum(v[0] for v in data),sum(v[1] for v in data),len(data))
print("Warm windows overlapping by more than zero",sum(v[2] for v in data))
print("Slowest warm query overlap",sum(v[3][0]>0 for v in data))
for name,values in [
    ("Extra ms",[x[4] for x in data]),
    ("Lower ms",[x[3][0] for x in data]),
    ("Upper ms",[x[3][1] for x in data]),
    ("Extra minus lower ms",[x[4]-x[3][0] for x in data]),
]:
    print(name,min(values),median(values),max(values))
PY
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
import json
from pathlib import Path
from study.bundle import scan
from study.protocol import sha
from study.review import FREEZE
from study.sandbox import read
root=Path(".local/study-poisson-clock-01")
src=root/"summary.json"
dst=Path("research/rehearsal/poisson-clock.json")
v=read(src)
assert v["freeze_sha256"]==FREEZE and v["plan_sha256"]==sha(root/"plan.json")
assert v["script_sha256"]==sha(Path("scripts/inspect_poisson_repeats.py"))
assert len(v["pairs"])==20 and len(v["original"])==20
assert {p["fixture"] for p in v["pairs"]}.isdisjoint({g["group_id"] for g in json.loads(Path(".local/study-main-01/groups.json").read_bytes())})
for record in v["pairs"]:
    assert record["plain"]["signature"]==record["watched"]["signature"]
    assert len(record["watched"]["generation_two_overlap_ms"])==4
scan(str(dst),src.read_bytes())
with dst.open("xb") as f:
    f.write(src.read_bytes())
print(sha(dst),v["worker_bytes"],read(root/"plan.json")["started_utc"])
PY
```

An additional read-only cross-check initially exited 1. It had incorrectly required runtime checks on gated queries to remain UNVERIFIED. The actual contract keeps the **reference** status unverified during execution and records runtime acceptance as PASS. The corrected assertion holds for both gated variants. The comparison kept the one failing neural pair, the large uninstrumented ID hybrid outlier and all recorded time.

```sh
set -e
taskset --cpu-list 0 python -B - <<'PY'
from collections import Counter
import json
from pathlib import Path
from statistics import median
r=json.loads(Path('research/rehearsal/poisson-clock.json').read_bytes())
counts=Counter()
deltas={}
assert len({(p['fixture'],p['method']) for p in r['pairs']})==20
for p in r['pairs']:
    a,b=p['plain'],p['watched']
    assert a['signature']==b['signature']
    assert a['signature']['execution']=='SUCCESS' and a['signature']['runtime']=='UNVERIFIED'
    key=p['method']
    counts[a['signature']['validation']]+=8
    counts[p['order'][0]]+=1
    both=key in ('corrected','hybrid','cold_correction')
    control='mixed' if both else 'single'
    assert b['threshold']==[2000,10,10]
    periods=b['generation_two_overlap_ms'][1:]
    for l,h in periods:
        assert 0<=l<=h
    counts[control+'-positive']+=sum(l>0 for l,h in periods)
    counts[control+'-absent']+=sum(h==0 for l,h in periods)
    for k in ('plain','watched'):
        vals=p[k]['ms'][1:]
        t=vals.index(max(vals))
        if both:
            assert r['original'][p['profile']+'/'+key]['slowest_position']==t+1
            assert periods[t][0]>0
        deltas.setdefault((k,control),[]).append(vals[t]-median(v for i,v in enumerate(vals) if i!=t))
for key,v in sorted(deltas.items()):
    print(key,len(v),[round(x,3) for x in (min(v),median(v),max(v))])
print(counts)
assert counts['plain']==counts['watched']==10
assert counts['mixed-positive']==12 and counts['mixed-absent']==24
assert counts['single-absent']==24
for k in ('id','ood_parameter','ood_condition','ood_geometry'):
    z=r['original'][k+'/hybrid']
    vals=z['paired_stage_median_excess_ms']
    lead=max(vals,key=vals.get)
    print(k,z['also_slowest_within_group'],[round(x,2) for x in z['median_ms']],lead,round(vals[lead],2))
PY
```

```sh
taskset --cpu-list 0 python -B - <<'PY'
import json
from pathlib import Path
from collections import Counter
r=json.loads(Path('research/rehearsal/poisson-clock.json').read_bytes())
print(Counter((p['method'],p['plain']['signature']['execution'],p['plain']['signature']['runtime'],p['plain']['signature']['validation']) for p in r['pairs']))
print(r['original'].keys())
PY
set -e
taskset --cpu-list 0 python -B - <<'PY'
from collections import Counter
import json
from pathlib import Path
from statistics import median
r=json.loads(Path('research/rehearsal/poisson-clock.json').read_bytes())
counts=Counter()
deltas={}
assert len({(p['fixture'],p['method']) for p in r['pairs']})==20
for p in r['pairs']:
    a,b=p['plain'],p['watched']
    assert a['signature']==b['signature']
    assert a['signature']['execution']=='SUCCESS' and a['signature']['runtime']==('PASS' if p['method'] in ('hybrid','cold_correction') else 'UNVERIFIED')
    key=p['method']
    counts[a['signature']['validation']]+=8
    counts[p['order'][0]]+=1
    both=key in ('corrected','hybrid','cold_correction')
    control='mixed' if both else 'single'
    assert b['threshold']==[2000,10,10]
    periods=b['generation_two_overlap_ms'][1:]
    for l,h in periods:
        assert 0<=l<=h
    counts[control+'-positive']+=sum(l>0 for l,h in periods)
    counts[control+'-absent']+=sum(h==0 for l,h in periods)
    for k in ('plain','watched'):
        vals=p[k]['ms'][1:]
        t=vals.index(max(vals))
        if both:
            assert r['original'][p['profile']+'/'+key]['slowest_position']==t+1
            assert periods[t][0]>0
        deltas.setdefault((k,control),[]).append(vals[t]-median(v for i,v in enumerate(vals) if i!=t))
for key,v in sorted(deltas.items()):
    print(key,len(v),[round(x,3) for x in (min(v),median(v),max(v))])
print(counts)
assert counts['plain']==counts['watched']==10
assert counts['mixed-positive']==12 and counts['mixed-absent']==24
assert counts['single-absent']==24
for k in ('id','ood_parameter','ood_condition','ood_geometry'):
    z=r['original'][k+'/hybrid']
    vals=z['paired_stage_median_excess_ms']
    lead=max(vals,key=vals.get)
    print(k,z['also_slowest_within_group'],[round(x,2) for x in z['median_ms']],lead,round(vals[lead],2))
PY
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from statistics import median
import json
s=json.loads(Path('research/rehearsal/poisson-clock.json').read_bytes())
for idx,p in enumerate(s['pairs']):
    if p['plain']['signature']['validation']!='PASS' or max(p['plain']['ms'][1:])>300:
        print(idx,p['profile'],p['method'],p['order'],p['plain']['signature'])
        for key in ('plain','watched'):
            print(key,[round(t,3) for t in p[key]['ms']])
PY
```

In 12/12 pairs using global correction, the full hybrid or the cold-correction variant, both ordinary and observed workers replicated the original slowest position. All twelve longest observed warm solves overlapped a generation-2 collection. The other 48 observed warm calls had a zero upper overlap bound. These four-fixture findings do not establish which events occurred during any original run. No timing was adjusted or replaced.

## 14 December 2026 UTC • local notice sources after archiving

The [supplement](../../docs/delivery/notice-sources.md) preserves the [original findings](notices.json). Initial inspection of package metadata and a sample of headers suggested following exact files, builds and shared parent recipes. No installation, environment change or external lookup was involved. [Event 143](../runs/000143.json) records the supplementary verification scope.

```sh
tools/ss-os note S25 --reason "Formal S25 remains blocked by absent bilateral written test conditions and final access authority. All 20 independent Poisson probe pairs matched, including a neural accuracy miss. Preserve the observed timing bounds in docs/reports/poisson-timing.md outside the archive. The restored records are being reassessed. Complete the private S31 notice review with a read-only inspection of the locally cached origins of 15 items and their sibling components. Reserve up to 10 CPU minutes and 20 MiB for supplementary records and the final integrity checks. No change to a license field, frozen artifact, installation, test role or right to transfer."
```

The [source check](../../scripts/trace_notice_sources.py) confirmed 22 archives in the existing inventory, nine retained notice paths, four empty installation lists, six illustrative headers and four sets of siblings with identical recipe bytes. It traced both missing metadata fields while leaving them unchanged. Negative checks rejected duplicate, linked and missing tar members, an altered hash, a symlink, an untrusted source inventory, an inconsistent header and a mismatch between sibling recipes. The independent re-reads also checked the component with a BSD recipe notice. The entire sequence below exited zero.

```sh
set -e
export RAYON_NUM_THREADS=1
taskset --cpu-list 0 ruff format scripts/trace_notice_sources.py
taskset --cpu-list 0 ruff check scripts/trace_notice_sources.py
taskset --cpu-list 0 python -m mypy --strict scripts/trace_notice_sources.py
taskset --cpu-list 0 python -I -S -B scripts/trace_notice_sources.py > /dev/null
set -e
taskset --cpu-list 0 python -I -S -B - <<'PY'
import hashlib,importlib.util,io,json,tempfile,tarfile,zipfile
from pathlib import Path
from unittest.mock import patch
spec=importlib.util.spec_from_file_location('notice','scripts/trace_notice_sources.py')
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
def rejects(label,fn,kind=ValueError):
    try:
        fn()
    except kind:
        print('Rejected',label)
        return
    raise AssertionError(label)
with tempfile.TemporaryDirectory() as work:
    loc=Path(work)/'fixture.conda'
    for typ,expected in [('ok',True),('duplicate',False),('symlink',False),('missing',False)]:
        raw=io.BytesIO()
        with tarfile.open(fileobj=raw,mode='w:zst') as stream:
            info=tarfile.TarInfo('info/index.json' if typ!='missing' else 'info/unrelated.json')
            if typ=='symlink':
                info.type=tarfile.SYMTYPE
                info.linkname='../something'
            else: info.size=2
            stream.addfile(info,io.BytesIO(b'{}'))
            if typ=='duplicate':stream.addfile(info,io.BytesIO(b'{}'))
        with zipfile.ZipFile(loc,'w') as archive:
            archive.writestr('info-fixture.tar.zst',raw.getvalue())
        if expected:assert mod.conda_files(loc,{'info/index.json'})=={'info/index.json':b'{}'}
        else:rejects(typ,lambda: mod.conda_files(loc,{'info/index.json'}))
    target=Path(work)/'link'
    target.symlink_to(loc.name)
    rejects('changed digest',lambda:mod.checked(loc,'1'*64))
    rejects('linked digest',lambda:mod.checked(target,mod.digest(loc.read_bytes())))
with patch.object(mod,'EXPECTED','0'*64):
    rejects('untrusted inventory',mod.trace)
real=mod.conda_files
def damaged(path,keys):
    files=real(path,keys)
    if path.name.startswith('libglu-'):files['include/GL/glu.h']+=b' '
    return files
with patch.object(mod,'conda_files',damaged):
    rejects('header disagreement',mod.trace)
def altered(path,keys):
    files=real(path,keys)
    if path.name.startswith('libfreetype6-'):files[mod.PARENT]+=b' '
    return files
with patch.object(mod,'conda_files',altered):
    rejects('sibling recipe disagreement',mod.trace)
a=mod.trace()
s=a['sources']
assert sum(r['original_gap'] for r in s.values())==15
assert {n for n,r in s.items() if not r['declared']}=={'trove-classifiers','libptscotch'}
assert {n for n,r in s.items() if r.get('payload_members')==0}=={'libfreetype','libgcc-ng','libstdcxx-ng','libgfortran'}
assert sum('header' in r for r in s.values())==6
print(len(s),'origins',sum(len(r['archived_notices']) for r in s.values()),'prior notice paths')
for k,v in sorted(s.items()):
    print(k,v.get('payload_members','wheel'),v.get('header',{}).get('first_marker_line','-'),v.get('parent_line','-'),v.get('title_lines','-'))
PY
set -eo pipefail
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
import json,sys,subprocess
from study.bundle import scan
from study.protocol import sha
dst=Path('research/rehearsal/notice-sources.json')
data=subprocess.check_output([sys.executable,'-I','-S','-B','scripts/trace_notice_sources.py'])
scan(str(dst),data)
r=json.loads(data)
assert len(r['sources'])==22 and sum(v['original_gap'] for v in r['sources'].values())==15
gcc=r['sources']['gcc']['archived_notices']['info/licenses/LICENSE']
recipe=Path('.local/study-notices-03/texts')/(gcc+'.txt')
assert sha(recipe)==gcc and recipe.read_bytes().startswith(b'BSD 3-clause license')
assert all(p.read_bytes()==recipe.read_bytes() for p in Path('.local/t008-reconstruction-01/conda-pkgs').glob('conda-gcc-specs-16.2.0-*/info/recipe/parent/LICENSE'))
print('GCC recipe digest',gcc)
with dst.open('xb') as f:f.write(data)
print(sha(dst),len(data),r["script_sha256"])
PY
taskset --cpu-list 0 python -I -S -B scripts/trace_notice_sources.py | cmp - research/rehearsal/notice-sources.json
set -eo pipefail
python -I -S -B scripts/trace_notice_sources.py | cmp - research/rehearsal/notice-sources.json
taskset --cpu-list 0 python -I -S -B - <<'PY'
from pathlib import Path
import hashlib,json
s=json.loads(Path('research/rehearsal/notice-sources.json').read_bytes())['sources']
for key in ('libfreetype','libgcc-ng','libgfortran','libstdcxx-ng'):
    print(key,s[key]['depends'])
p=Path('.local/t008-reconstruction-01/conda-pkgs')
(recipe,)=p.glob('conda-gcc-specs-16.2.0-*/info/recipe/parent/LICENSE')
assert hashlib.sha256(recipe.read_bytes()).hexdigest()==s['gcc']['archived_notices']['info/licenses/LICENSE']
print('Recipe heading matches retained component notice',recipe.read_text().splitlines()[0])
PY
```

The [record](notice-sources.json) contains 11,436 bytes and has SHA256 `f34a86b2b6733fb40700984deae42ba8566525c84a7bf535472c18b65bacaf00`. It covers all 15 distinct original questions, with seven additional components for comparison. No source was reclassified. Collection of supporting evidence cannot grant any right to distribute an artifact.

## 14 December 2026 UTC • independent restoration assessment

The [restore check](../../docs/delivery/restoration.md) continues from the separate kit above. The original software and data remained unchanged. In a new analysis directory on the extracted copy the same measurement, statistical, independent integration and export programs processed the archived observations a second time. No timed solve was repeated for this analysis. The initial scoring took 326.14 seconds and the independent field check took 96.45 seconds.

```sh
set -e
umask 077
cd .local/study-restore-main-01
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLCONFIGDIR="$PWD/.local/study-main-01/plot-config"
FREEZE=9922a3a777ae621cdf8c311e1ee8254b59a39c49d1c85719b015a16567141704
python -B -m study.evaluate study-main-01 --digest "$FREEZE" --output repeat-01
python -B -m study.statistics study-main-01 --digest "$FREEZE" --input repeat-01
python -B -m study.audit study-main-01 --digest "$FREEZE" --input repeat-01
python -B -m study.export study-main-01 --digest "$FREEZE" --input repeat-01 --output preview-repeat-01
python -B -m study.supplement study-main-01 --digest "$FREEZE" --check
```

```sh
set -e
cd .local/study-restore-main-01
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from study.sandbox import read
from study.protocol import sha
root=Path('.local/study-main-01')
first,second=root/'assessment',root/'repeat-01'
new,old=root/'preview-repeat-01',Path('research/rehearsal/results')
assert sha(first/'observations.jsonl') == sha(second/'observations.jsonl')
print("Observations",sha(second/'observations.jsonl'))
for filename,ignore in [('assessment.json',{'assessed_utc','seconds'}),('summary.json',{'assessment_sha256'}),('independent.json',{'seconds','summary_sha256'})]:
    a,b=read(first/filename),read(second/filename)
    diff={k for k in set(a)|set(b) if a.get(k)!=b.get(k)}
    print(filename,sorted(diff),sha(second/filename))
    assert diff <= ignore
a,b=read(old/'index.json'),read(new/'index.json')
assert a.keys()==b.keys() and set(a['files'])==set(b['files'])
assert all(a[k]==b[k] for k in a if k not in ('summary_sha256','files'))
for name in b['files']:
    assert sha(new/name)==b['files'][name] and sha(old/name)==a['files'][name]
changes={k for k in a['files'] if a['files'][k]!=b['files'][k]}
print("Export",sha(new/'index.json'),"changed files",sorted(changes))
assert changes<= {'assessment.json','independent.json'}
print("CSV",len(list(new.glob('*.csv'))),"PNG",len(list(new.glob('*.png'))))
PY
PYTHONPATH=tools python -S -B -m study.review
```

All commands above returned zero. The [original export](results/index.json) and the regenerated records agreed on observations SHA256 `6aeb0401307b0302860281248b923ece8ad079e78fcd77a826d65dfb0a476332`. The latter export index SHA256 is `037b10f1cbd21b0ed4bc3c76cde4dacf0f845943255eb0d98a6faa4f16e7958b`. All 3,332 data rows across 10 CSV files, five PNG images and the completion record matched byte for byte. Only timestamps, analysis durations and dependent digests changed. Independent measurement found zero grade mismatches for the 6,154 available fields.

The post-use payload check first exited 1 after the hashes agreed. It matched a substring in `scripts/t004_final_numerics.py`, an archived numerical source file. The separate reader checked all names. The corrected test validates path components, the reader's allowlist and the exact three authorized data roles. It never uses an official data path.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from collections import Counter
import stat
from study.protocol import sha
from study.sandbox import read
p=Path('.local/study-pack-main-01')
root=Path('.local/study-restore-main-01')
summary=read(p/'inventory-summary.json')
assert sha(p/'scientific-solvers-private.zip')==summary['archive_sha256']=='a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952'
assert sha(p/'unpack_kit.py')==sha(Path('tools/study/unpack_kit.py'))==summary['reader_sha256']=='9109d1aa747e0d23665bbf9dbb9bd7995e39af3478fcc5bb9474b4a1782206af'
assert sha(root/'INVENTORY.json')==summary['inventory_sha256']=='9665e4521e97b8530a2ca2babcfa6b00fec2e38b7c23d67bad6d73b71f21e7ee'
manifest=read(root/'INVENTORY.json')
files=manifest.pop('files')
assert all(summary[k]==v for k,v in manifest.items())
counts=Counter()
sizes=Counter()
origins=Counter()
for name,r in files.items():
    file=root/name
    assert file.is_file() and not file.is_symlink() and file.stat().st_nlink==1
    assert stat.S_IMODE(file.stat().st_mode)==(0o700 if name=='tools/ss-os' else 0o600)
    assert file.stat().st_size==r['bytes'] and sha(file)==r['sha256'],name
    counts[r["part"]]+=1
    sizes[r["part"]]+=r["bytes"]
    origins[r["origin"]]+=1
assert dict(counts)==summary["group_files"] and dict(sizes)==summary["group_bytes"]
assert dict(origins)==summary["origin_counts"]
assert len(files)==summary["files"] and sum(sizes.values())==summary["payload_bytes"]
assert not any("final_" in name or name.endswith((".docx",".docxs")) for name in files)
assert not list((root/'.local/study-main-01/units/000892/worker').iterdir())
print("Rechecked the original payload after replay",len(files),sum(sizes.values()),dict(sorted(counts.items())))
PY
```

```sh
PYTHONPATH=tools python -S -B - <<'PY'
from pathlib import Path
import json
from study.unpack_kit import allowed
p=Path('.local/study-restore-main-01/INVENTORY.json')
paths=json.loads(p.read_bytes())['files']
hits=[k for k in paths if "final_" in k or k.endswith((".docx",".docxs"))]
print("Substring", len(hits),hits[:10])
for name in paths:allowed(name)
print("All members passed the reader's checks.")
PY
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B - <<'PY'
from pathlib import Path
from collections import Counter
import stat
from study.protocol import sha
from study.sandbox import read
p=Path('.local/study-pack-main-01')
root=Path('.local/study-restore-main-01')
summary=read(p/'inventory-summary.json')
assert sha(p/'scientific-solvers-private.zip')==summary['archive_sha256']=='a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952'
assert sha(p/'unpack_kit.py')==sha(Path('tools/study/unpack_kit.py'))==summary['reader_sha256']=='9109d1aa747e0d23665bbf9dbb9bd7995e39af3478fcc5bb9474b4a1782206af'
assert sha(root/'INVENTORY.json')==summary['inventory_sha256']=='9665e4521e97b8530a2ca2babcfa6b00fec2e38b7c23d67bad6d73b71f21e7ee'
manifest=read(root/'INVENTORY.json')
files=manifest.pop('files')
assert all(summary[k]==v for k,v in manifest.items())
counts=Counter()
sizes=Counter()
origins=Counter()
for name,r in files.items():
    file=root/name
    assert file.is_file() and not file.is_symlink() and file.stat().st_nlink==1
    assert stat.S_IMODE(file.stat().st_mode)==(0o700 if name=='tools/ss-os' else 0o600)
    assert file.stat().st_size==r['bytes'] and sha(file)==r['sha256'],name
    counts[r["part"]]+=1
    sizes[r["part"]]+=r["bytes"]
    origins[r["origin"]]+=1
assert dict(counts)==summary["group_files"] and dict(sizes)==summary["group_bytes"]
assert dict(origins)==summary["origin_counts"]
assert len(files)==summary["files"] and sum(sizes.values())==summary["payload_bytes"]
from study.unpack_kit import allowed
for name in files:
    allowed(name)
    assert not any(v.startswith("final_") for v in Path(name).parts)
    assert not name.lower().endswith((".docx",".docxs"))
    if name.startswith(".local/s10-01/"):
        tail=Path(name).parts[2:]
        assert (len(tail)==1 and tail[0] in {"complete.json","sources.json","producers.json"}) or (len(tail)==3 and tail[0] in {"poisson","heat","transport"} and tail[1] in {"train","validation","calibration"})
assert not list((root/'.local/study-main-01/units/000892/worker').iterdir())
print("Rechecked the original payload after replay",len(files),sum(sizes.values()),dict(sorted(counts.items())))
PY
```

The corrected command exited zero after hashing all 100,869 original files with 965,174,640 bytes and verifying permissions, file counts and origins. The later replay outputs are outside the original inventory. The empty worker for unit 892 remained empty.

```sh
set -e
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B - <<'PY'
from pathlib import Path
from scientific_solvers import dataset as ds
from study.sandbox import read
from study.protocol import sha,timestamp
from study.bundle import scan
base=Path("research/rehearsal")
archive=Path(".local/study-pack-main-01")
copy=Path(".local/study-restore-main-01")
kit=read(archive/"inventory-summary.json")
new=copy/".local/study-replay-main-01"
data=read(new/"replay.json")
cells=read(new/"reconciliation.json")
m=data["matrix"]
prior=read(base/"reproduction.json")
results=copy/".local/study-main-01/preview-repeat-01"
old=read(base/"results/index.json")
rep=read(results/"index.json")
for key in ("freeze_sha256","wheel_sha256"):
    assert kit[key]==data[key]==prior[key]
assert kit["archive_sha256"]=='a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952'
assert kit["reader_sha256"]==sha(archive/"unpack_kit.py")==sha(Path("tools/study/unpack_kit.py"))
assert kit["inventory_sha256"]==sha(copy/"INVENTORY.json")
assert cells["replay_sha256"]==sha(new/"replay.json")
assert m["differences_sha256"]==sha(new/"differences.jsonl")
assert data["official_labels"] is False and data["client_witness"] is None
assert not m["issues"] and not data["unresolved"]
assert old["observations_sha256"]==rep["observations_sha256"]
assert sha(copy/base/"review.json")==sha(base/"review.json")
n={ext:sum(name.endswith(ext) and rep["files"][name]==digest for name,digest in old["files"].items()) for ext in (".csv",".png")}
assert n=={".csv":10,".png":5}
example=copy/".local/source-examples-01"
source_files={}
for rec in data["examples"]:
    name=rec["family"]+"-"+rec["method"]
    actual=read(example/(name+".json"))
    assert actual["field_sha256"]==rec["sha256"]
    source_files[name]=rec["sha256"]
assert len(source_files)==12
record={
  "recorded_utc":timestamp(),
  "scope":"Codex private snapshot check on the same host and disk. No approval for transfer, release or distribution.",
  "journal_at_pack":141,"snapshot_event_sha256":sha(copy/"research/runs/000141.json"),
  "review_sha256":sha(base/"review.json"),
  "summary_sha256":sha(archive/"inventory-summary.json"),
  "kit":kit,
  "restoration":{
    "copy_verified":True,
    "initial_exact_tree_checks":2,
    "members_rehashed_after_use":kit["files"],
    "empty_workers":[".local/study-main-01/units/000892/worker"],
    "source_cli_matches":source_files,
    "custom_transport_field_sha256":read(example/"transport-shift.json")["field_sha256"],
    "python_heat_field_sha256":ds.digest(ds.encode(read(copy/".local/example-query/heat.json")["query"]["field"])),
    "environment":data["environment"], "tests":data["tests"],
    "browser_receipts":{k:sha(copy/".local"/folder/"inspection.json") for k,folder in (
        ("explorer","study-browser-restored-01"),("viewer","study-field-check-main-02"))},
    "references":[{k:d[k] for k in ("family","count","identical","selected_sha256","field_max_abs","scalar_max_abs","reload_max_abs")} for d in data["references"]],
    "demo":{k:data["demo"][k] for k in ("attempts","successes","exhausted","signature_sha256")},
    "examples":len(data["examples"]),"seconds":data["seconds"],
    "original_replay_sha256":sha(base/"reproduction.json"),"restored_replay_sha256":sha(new/"replay.json"),
    "reconciliation_sha256":sha(new/"reconciliation.json"),
    "replayed_units":cells["replayed_units"],"skipped_units":cells["skipped_units"],
    "cells":len(cells["cells"]),"maximum_aggregate_difference":cells["maximum_aggregate_difference"],
    "matrix":{k:m[k] for k in ("accounted","differences_sha256","fields","byte_identical_fields","nominal","nominal_validation","interventions","stress_execution","issues","max_field_difference","max_scalar_difference","timing_scope")},
  },
  "fresh_analysis":{
    "original_export_sha256":sha(base/"results/index.json"),"export_sha256":sha(results/"index.json"),
    "observations_sha256":rep["observations_sha256"],"summary_sha256":rep["summary_sha256"],
    "identical_tables_and_figures":n,"rows":rep["rows"],
    "grade_mismatches":read(results/"independent.json")["grade_mismatches"],
    "assessment_seconds":read(results/"assessment.json")["seconds"],
    "independent_seconds":read(results/"independent.json")["seconds"],
  }
}
dst=base/"restoration.json"
scan(str(dst),ds.encode(record))
ds.write_json(dst,record)
print(sha(dst),sha(new/"replay.json"),record["fresh_analysis"])
PY
```

The write-once [restoration receipt](restoration.json) has SHA256 `ef0fb00be31b594840435d7c8ec37ddd9061484bfdd3c1c46dc4937b544931c1`. No client witness or transfer occurred. This local disk check leaves independent host and storage recovery open.

## 14 December 2026 UTC • read-only verification after use

The [verifier](../../scripts/check_restored_study.py) first passed the following sequence for the original payload, matched comparison, replay records and exports. The standard mode checks current evidence without opening the private tree. The local mode additionally reads the recorded archive and restoration.

```sh
set -e
export PYTHONPATH=tools MYPYPATH=tools
ruff format scripts/check_restored_study.py
ruff check scripts/check_restored_study.py
python -m mypy --strict scripts/check_restored_study.py
python -S -B scripts/check_restored_study.py
python -S -B scripts/check_restored_study.py --local
```

The separate inventory of added outputs found eight additional directories alongside the original members. The additional content includes examples, two browser inspections, independent numerical replay, offline assessment, exports and caches. The following independent traversal binds the 35 directory names, 177 new files and 139,586,783 bytes. The canonical SHA256 is `d184bb9d8a83009cacea2c262702c021d39d8d25b5d400348588196f8426a1c2`.

```sh
taskset --cpu-list 0 python -I -S -B - <<'PY'
from pathlib import Path
import json
root=Path(".local/study-restore-main-01")
data=json.loads((root/'INVENTORY.json').read_bytes())
files=set(data['files'])|{'INVENTORY.json'}
dirs={'.local/study-main-01/units/000892/worker'}
for key in files|dirs:
    k=key.rpartition('/')[0]
    while k and k not in dirs:
        dirs.add(k)
        k=k.rpartition('/')[0]
extras=[]
for folder in [root]+[root/d for d in dirs]:
    for child in folder.iterdir():
        key=child.relative_to(root).as_posix()
        if key not in files and key not in dirs:
            extras.append((key,child.is_dir() and not child.is_symlink(),oct(child.lstat().st_mode)[-3:]))
print(len(extras),sorted(extras)[:20])
PY
taskset --cpu-list 0 python -I -S -B - <<'PY'
from pathlib import Path
from collections import Counter
import stat
root=Path(".local/study-restore-main-01")
for name in [".local/example-query",".local/source-examples-01",".local/study-browser-restored-01",".local/study-field-check-main-02",".local/study-main-01/plot-config",".local/study-main-01/preview-repeat-01",".local/study-main-01/repeat-01",".local/study-replay-main-01"]:
    src=root/name
    items=[(p,p.lstat()) for p in src.rglob('*')]
    print(name,len(items),sum(t.st_size for p,t in items if stat.S_ISREG(t.st_mode)),Counter((oct(t.st_mode),t.st_nlink if not stat.S_ISDIR(t.st_mode) else None) for p,t in items))
    print([str(p.relative_to(src)) for p,t in items if stat.S_ISLNK(t.st_mode) or p.name.startswith('final_')][:4])
PY
taskset --cpu-list 0 python -I -S -B - <<'PY'
from pathlib import Path
import os,json,hashlib,stat
root=Path(".local/study-restore-main-01")
data={}
groups=[".local/example-query",".local/source-examples-01",".local/study-browser-restored-01",".local/study-field-check-main-02",".local/study-main-01/plot-config",".local/study-main-01/preview-repeat-01",".local/study-main-01/repeat-01",".local/study-replay-main-01"]
for name in groups:
    base=root/name
    for parent,dirs,files in os.walk(base):
        assert not any(n.startswith("final_") for n in dirs+files)
        for obj in [Path(parent)]+[Path(parent)/p for p in files]:
            key=str(obj.relative_to(root))
            info=obj.lstat()
            assert key not in data and not info.st_mode&0o077
            if stat.S_ISDIR(info.st_mode):
                assert stat.S_IMODE(info.st_mode)==0o700
                data[key]=None
            else:
                assert stat.S_ISREG(info.st_mode) and info.st_nlink==1
                data[key]=[stat.S_IMODE(info.st_mode),info.st_size,hashlib.sha256(obj.read_bytes()).hexdigest()]
        assert all(not (Path(parent)/d).is_symlink() for d in dirs)
raw=json.dumps(data,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
print(hashlib.sha256(raw).hexdigest(),len(data),sum(v is not None for v in data.values()),sum(v[1] for v in data.values() if v))
PY
```

I extended the local check to compare those exact paths, hashes and modes, detect unrelated additions and verify that the empty worker is still empty. A repeat of the first command sequence stopped at Ruff F402 because the imported digest helper shared a name with an existing loop variable. Renaming the variable resolved it. The entire sequence then passed again. The test below rejected 14 malformed or inconsistent inputs and independently checked that changes and deletions alter the output digest. The file mutations use only temporary fixtures.

```sh
set -e
PYTHONPATH=tools:scripts python -S -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from ss_os.plan import digest, file_hash
import check_restored_study as c
def reject(label,fn):
    try:
        fn()
    except (OSError,ValueError):
        print('Rejected',label)
        return
    raise AssertionError(label)
with TemporaryDirectory() as sandbox:
    root=Path(sandbox)
    original=root/'src/test.py'
    receipt=root/'.local/study-main-01/units/000892/receipt.json'
    empty=receipt.parent/'worker'
    out=root/'.local/replay'
    dirs=(out.relative_to(root).as_posix(),)
    for folder in (original.parent,empty,out):
        folder.mkdir(parents=True)
        while folder!=root.parent:
            folder.chmod(0o700)
            folder=folder.parent
    index=root/'INVENTORY.json'
    for f in (original,receipt,index):
        f.write_bytes(b'{}\n')
        f.chmod(0o600)
    files={str(f.relative_to(root)):{'sha256':file_hash(f)} for f in (original,receipt)}
    workers=[str(empty.relative_to(root))]
    def check():c.payload(root,files,workers,dirs)
    check()
    original.write_bytes(b'new')
    reject('different bytes',check)
    original.write_bytes(b'{}\n')
    original.chmod(0o644)
    reject('changed mode',check)
    original.chmod(0o600)
    alias=out/'alias'
    alias.hardlink_to(original)
    reject('hard link',check)
    alias.unlink()
    alias.symlink_to(original)
    reject('symlink in output',lambda:c.derived(root,dirs))
    alias.unlink()
    hidden=empty/'trace'
    hidden.write_bytes(b'hidden')
    reject('occupied interrupted worker',check)
    hidden.unlink()
    extra=root/'extra'
    extra.touch()
    reject('unregistered path',check)
    extra.unlink()
    original.parent.rename(root/'other')
    original.parent.symlink_to(root/'other',target_is_directory=True)
    reject('linked parent',check)
    original.parent.unlink()
    (root/'other').rename(root/'src')
    original.unlink()
    reject('lost payload',check)
    reject('traversal',lambda:c.payload(root,{'../test':{}},[],()))
    trial=out/'trial'
    trial.write_bytes(b'T')
    trial.chmod(0o600)
    before=c.derived(root,dirs)
    assert before==digest({'.local/replay':None,'.local/replay/trial':[0o600,1,file_hash(trial)]})
    trial.write_bytes(b'X')
    assert before!=c.derived(root,dirs)
    trial.chmod(0o644)
    reject('public output',lambda:c.derived(root,dirs))
    trial.chmod(0o600)
    trial.rename(out/'final_unexpected')
    reject('reserved name',lambda:c.derived(root,dirs))
    trial=out/'final_unexpected'
    trial.unlink()
    assert before!=c.derived(root,dirs)
with patch.object(c,'RESTORATION','0'*64):
    reject('untrusted restoration',lambda:c.portable(Path.cwd()))
with patch.object(c,'SUPPLEMENTS',{'poisson-clock':('inspect_poisson_repeats','0'*64)}):
    reject('untrusted supplement',lambda:c.portable(Path.cwd()))
with patch.object(c,'record',lambda root:{}):
    reject('outdated review',lambda:c.portable(Path.cwd()))
print('Negative cases and independent canonical output hash checked.')
PY
```

The original records and verified copy were left unchanged. This check is specific to the study dated 14 December 2026 UTC.

## 14 December 2026 UTC • final internal verification

The first full run reached the three new scripts after the core, numerical, OS and study tests had passed. The following type check exited 1 because only the tools directory was in the mypy search path. Four imports were treated as installed untyped packages. Adding the source directory to the search path fixed discovery without changing the environment, type rules or solver code. The second command passed.

```sh
MYPYPATH=tools python -m mypy --strict scripts/check_restored_study.py scripts/inspect_poisson_repeats.py scripts/trace_notice_sources.py
```

```sh
PYTHONPATH=src:tools MYPYPATH=src:tools python -m mypy --strict scripts/check_restored_study.py scripts/inspect_poisson_repeats.py scripts/trace_notice_sources.py
```

The OS handoff preserves the distinction between the separate development campaign and the original formal task graph. The subsequent complete sequence exited zero.

```sh
tools/ss-os note S25 --reason "Uncommitted main ed9c229. G2 verified 24/24. Private technical work for S25 through S32 completed on a separate development allocation. See docs/delivery/restoration.md, docs/reports/final-research.pdf and research/rehearsal/README.md. Recheck with PYTHONPATH=tools python -S -B scripts/check_restored_study.py --local. All 3072 primary assignments returned. Keep the two ablation interruptions, eight missing timings and 156 neural misses. Both numerical replays matched 6154 fields. All ten regenerated tables and five plots matched. The remaining 31 formal plan days cannot be scheduled before release. S25 is blocked by missing bilateral written test conditions and separate final access authority. When supplied, compare the signed version against docs/project/test-schedule-v2.md and review roles, target and budget before starting a new freeze. Keep the 768 official fields sealed. No formal G3 credit, client witness, transfer or acceptance."
```

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
set -eo pipefail
python -m pytest -q -p no:cacheprovider
python -m pytest -q -p no:cacheprovider -m 'integration and numerical'
python3 -B -m unittest discover -s tools
ruff format --check .
ruff check .
python -m mypy
ruff format --check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage2_review.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py
ruff check tools/ss-os tools/ss_os/*.py tools/test_ss_os.py scripts/check_context.py scripts/pilot_probe.py scripts/stage2_review.py scripts/compare_routes.py scripts/transport_comparison.py scripts/heat_comparison.py scripts/poisson_comparison.py scripts/poisson_strips.py scripts/poisson_diagnostics.py scripts/poisson_recovery.py scripts/stage1_compare.py scripts/stage1_execute.py scripts/stage1_train.py scripts/stage1_trial.py scripts/stage1_datasets.py scripts/runtime_isolation.py scripts/t004_heat_refinement.py scripts/t004_reference_solvers.py
python -m mypy --strict tools/ss_os tools/test_ss_os.py scripts/check_context.py
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
tools/ss-os cover G2
export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset --cpu-list 0 python -B -m unittest -q study.checks study.review_checks study.field_checks study.interruption_checks study.interval_checks study.reconciliation_checks
ruff format --check tools/study/*.py
ruff check tools/study/*.py
python -m mypy --strict src tools/study
node --check tools/study/explorer.js
node --check tools/study/fields.js
node --check tools/study/fields_check.js
PYTHONPATH=tools python -S -B -m study.review --preflight
PYTHONPATH=tools python -S -B -c "from study.review import record; from pathlib import Path; print(record(Path.cwd())['audit'])"
ruff format --check scripts/check_restored_study.py scripts/inspect_poisson_repeats.py scripts/trace_notice_sources.py
ruff check scripts/check_restored_study.py scripts/inspect_poisson_repeats.py scripts/trace_notice_sources.py
MYPYPATH=src:tools python -m mypy --strict scripts/check_restored_study.py scripts/inspect_poisson_repeats.py scripts/trace_notice_sources.py
python -B scripts/inspect_poisson_repeats.py study-poisson-clock-01
python -I -S -B scripts/trace_notice_sources.py | cmp - research/rehearsal/notice-sources.json
PYTHONPATH=tools python -S -B -m study.review
PYTHONPATH=tools python -S -B scripts/check_restored_study.py --local
PYTHONPATH=scripts taskset --cpu-list 0 python -S -B - <<'PY'
from pathlib import Path
from urllib.parse import urlparse,unquote
from check_context import prose_only
import re
links=0
fragments=0
problems=[]
for doc in map(Path,['README.md','docs/README.md','docs/delivery/local-replay.md','docs/delivery/review.md','docs/delivery/development-review.md','docs/development/rehearsal-protocol.md','research/rehearsal/README.md','docs/reports/final-research.md','docs/reports/reproduction.md','docs/delivery/restoration.md','docs/delivery/notice-sources.md','docs/reports/poisson-timing.md']):
    assert doc.is_file(),doc
    for s in re.findall(r'\[[^\]\n]+\]\(([^\s)]+)\)',prose_only(doc.read_text())):
        dest=urlparse(s)
        if dest.scheme: continue
        links+=1
        file=(doc.parent/unquote(dest.path)).resolve() if dest.path else doc.resolve()
        if not file.is_relative_to(Path.cwd()) or not file.exists():
            problems.append([str(doc),s])
        elif dest.fragment:
            fragments+=1
            targets={re.sub(r'[^\w -]','',title.lower()).replace(' ','-') for title in re.findall(r'^#+ (.+)$',prose_only(file.read_text()),re.M)}
            if unquote(dest.fragment) not in targets: problems.append([str(doc),s,sorted(targets)[:5]])
print('Links',links,'anchors',fragments,'issues',len(problems))
for issue in problems: print(issue)
assert not problems
PY
```

The development prefix passed 183 core and 84 numerical tests including the CUDA-specific check. The OS passed 14 checks and the study tooling passed 46. The intentional four-failure record in the latter checks exercises interruption accounting on a temporary fixture. Format, lint, type, JavaScript syntax, local links, internal reviews, membership, G2, the timing and component checks all passed. The independent CPU prefix still records its one CUDA skip.

Finally the four shell blocks in the three supplementary documents were checked against their literal reviewed text and run in fresh shells. The standalone reader reported 100,869 files. The archive-only mode made no extraction. The local verification read all original and later files. Each shell exited zero.

```sh
set -e
taskset --cpu-list 0 python -I -S -B - <<'PY'
from pathlib import Path
import re,subprocess
known=iter(["set -e\ncd .local/study-pack-main-01\nREADER_SHA256=9109d1aa747e0d23665bbf9dbb9bd7995e39af3478fcc5bb9474b4a1782206af\nKIT_SHA256=a01e146f070b5fe45293a6c95bdacc07eb1a06bd0a952851611aa860caefb952\nprintf '%s  %s\\n' \"$READER_SHA256\" unpack_kit.py | sha256sum --check\nprintf '%s  %s\\n' \"$KIT_SHA256\" scientific-solvers-private.zip | sha256sum --check\npython -I -S -B unpack_kit.py scientific-solvers-private.zip --sha256 \"$KIT_SHA256\"","PYTHONPATH=tools python -S -B scripts/check_restored_study.py\nPYTHONPATH=tools python -S -B scripts/check_restored_study.py --local","set -eo pipefail\npython -I -S -B scripts/trace_notice_sources.py | cmp - research/rehearsal/notice-sources.json","export PYTHONPATH=src:tools OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1\npython -B scripts/inspect_poisson_repeats.py study-poisson-clock-01"])
for name in ['delivery/restoration','delivery/notice-sources','reports/poisson-timing']:
    path=Path('docs/'+name+'.md')
    blocks=re.findall(r'^```sh\n(.*?)\n```$',path.read_text(),re.M|re.S)
    print(path,len(blocks),flush=True)
    assert len(blocks)==(2 if name=='delivery/restoration' else 1)
    for code in blocks:
        assert code==next(known)
        subprocess.run(["bash","-eo","pipefail","-c",code],check=True)
PY
```

The checkout remains on main at ed9c229 with local work and prior edits, without a new commit. The ignored archive, recovery copy and replay records remain private. A whitespace scan of new files found one previously sealed space in the S04 review line 7. Its accepted evidence was preserved. No new source or documentation in this follow-up had trailing whitespace.

```sh
set -e
git status --short --branch
git diff --check
git check-ignore .local/study-pack-main-01/scientific-solvers-private.zip .local/study-restore-main-01/INVENTORY.json .local/study-replay-main-01/replay.json
python -I -S -B - <<'PY'
from pathlib import Path
from collections import Counter
import subprocess
def files(*args):
    return [Path(p.decode()) for p in subprocess.check_output(['git','ls-files','-z',*args]).split(b'\0') if p]
new=files('--others','--exclude-standard')
staged=files('--cached')
assert not any(f.parts[0]=='.local' or f.suffix.lower() in {'.pt','.pkl','.docx','.docxs','.zip','.pem','.key','.npz','.whl','.tar','.ckpt'} for f in new+staged)
lines=[]
ends=[]
for f in new:
    if f.suffix in {'.py','.md','.js','.toml','.html','.yaml','.yml'} or f.name=='ss-os':
        src=f.read_text()
        if not src.endswith('\n'):ends.append(str(f))
        for i,s in enumerate(src.splitlines(),1):
            if s.rstrip()!=s:lines.append((str(f),i))
print('New worktree files',len(new),Counter(f.suffix for f in new))
print('Trailing whitespace',len(lines),lines[:6],'missing final newline',ends[:8])
assert lines==[('research/evidence/S04/review-01.md',7)] and not ends
print('Reported artifacts',[(k,Path(k).stat().st_size) for k in ('docs/reports/final-research.pdf','docs/reports/study-explorer.html','.local/study-main-01/fields/index.html','.local/study-pack-main-01/scientific-solvers-private.zip')])
PY
```

The following final state check expects exit 1 only from the pending G3 coverage request. Conditional handling preserves failures on other status codes. The available technical work is complete within the private development scope. A future formal campaign needs the actual written schedule and release scope. Preserve the development snapshots and use new identities for any authorized run.

```sh
set -eo pipefail
python3 -B scripts/check_context.py
git diff --check
tools/ss-os validate
tools/ss-os cover G2
tools/ss-os next
if tools/ss-os cover G3; then echo 'Unexpected formal status' >&2; exit 1; else test "$?" -eq 1; fi
PYTHONPATH=tools python -S -B -m study.review
PYTHONPATH=tools python -S -B scripts/check_restored_study.py
PYTHONPATH=scripts taskset --cpu-list 0 python -S -B - <<'PY'
from pathlib import Path
from urllib.parse import urlparse,unquote
from check_context import prose_only
import re
links=0
fragments=0
problems=[]
for doc in map(Path,['README.md','docs/README.md','docs/delivery/local-replay.md','docs/delivery/review.md','docs/delivery/development-review.md','docs/development/rehearsal-protocol.md','research/rehearsal/README.md','docs/reports/final-research.md','docs/reports/reproduction.md','docs/delivery/restoration.md','docs/delivery/notice-sources.md','docs/reports/poisson-timing.md']):
    assert doc.is_file(),doc
    for s in re.findall(r'\[[^\]\n]+\]\(([^\s)]+)\)',prose_only(doc.read_text())):
        dest=urlparse(s)
        if dest.scheme: continue
        links+=1
        file=(doc.parent/unquote(dest.path)).resolve() if dest.path else doc.resolve()
        if not file.is_relative_to(Path.cwd()) or not file.exists():
            problems.append([str(doc),s])
        elif dest.fragment:
            fragments+=1
            targets={re.sub(r'[^\w -]','',title.lower()).replace(' ','-') for title in re.findall(r'^#+ (.+)$',prose_only(file.read_text()),re.M)}
            if unquote(dest.fragment) not in targets: problems.append([str(doc),s,sorted(targets)[:5]])
print('Links',links,'anchors',fragments,'issues',len(problems))
for issue in problems: print(issue)
assert not problems
PY
```
