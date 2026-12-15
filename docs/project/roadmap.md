# Scientific Solvers • Six-month solo research plan

**Owner-approved internal schedule, 14 December 2026.** One developer aims to finish research, software, all reports and a verified delivery package within six development months (D1–D6). The [client brief](../references/sources.md) uses eight project months (M1–M8). Align the two start dates at S01. Formal reviews remain at M4, M6 and M8 unless changed in writing. Seek early reproduction and final review as soon as the package is ready. Client decisions, permissions and witnessed results remain external dependencies.

Use the [32 work packages](../tasks/solo-work.md) for estimates and checks, the [stage matrix](requirements.md) for client evidence and the [current state](../STATUS.md) for progress.

## Research objective

For a parameterised PDE query, return a field or trajectory, the executed strategy, solver status, diagnostic evidence and measured cost. Determine when a neural proposal, local solve or classical recovery improves the accuracy, latency and reliability trade-off relative to the same classical problem. Deliver a Python research toolbox with independently callable classical and neural paths.

| Question | Paired contrast | Decision evidence |
|---|---|---|
| Where does prediction generalise? | Neural versus tuned classical by family and shift | Error distribution, target attainment, latency and memory |
| Can a cheap diagnostic support selective correction? | Frozen indicator versus assembled residual and unconditional correction | Coverage at observed false-accept risk, diagnostic time and total time |
| When does decomposition help? | Global versus decomposed, then classical versus neural local proposals | Interface defects, work per sweep, rejected proposals, recovery and wall time |
| How do transient errors propagate? | Heat and transport with and without scheduled recovery | Checkpoint and trajectory error, energy or mass drift, time to recovery |
| When does a strategy repay preparation cost? | Identical workload at increasing query counts | Measured online cost and amortised data, training, calibration and setup costs |

A finding of no advantage is a valid research outcome. A missing required workflow, a failed agreed target or an unsupported claim remains visible in the review record.

## Schedule and capacity

The owner handles design, implementation, testing, analysis, writing and coordination sequentially. Start one card at a time. Use a separate verification pass with independent reference values, clean-process replay and a recorded checklist. Label self-review explicitly. No second developer or standing reviewer is assumed.

| Month | Planned sequence | Internal exit | Active days | Reserve |
|---|---|---|---:|---:|
| D1 | S01–08 · Scope, interfaces, three classical solvers, pilot | Recheck existing results, measure time and storage per family, reload a neural model and send test conditions for review when authorized. | 16 | 4 |
| D2 | S09–12 · Allocation, data, models, measurements | Three qualified catalogs, reloadable predictors and a paired runner. Final data access denied. | 16 | 4 |
| D3 | S13–16 then S17–20 · Baselines, report 1, Poisson hybrid | Stage 1 package ready by day 7. Demonstrate correction, recovery, local coupling and failure paths by month end. | 17 | 3 |
| D4 | S21–24 · Heat, transport, integration, report 2 | Demonstrate all twelve family and method combinations on development inputs. Close written test conditions for D5. | 16 | 4 |
| D5 | S25–28 · Freeze, paired runs, ablations, statistics | Reconciled experiment ledger, tables, uncertainty and lifecycle curves. | 16 | 4 |
| D6 | S29–32 · Reproduction, English report, restore, demonstration | Verify all six deliverable groups by day 15. Reserve the last week for defects, rehearsal and authorized handoff. | 15 | 5 |

**Capacity assumption** — 20 available working days per month, 96 active days plus 24 reserve days across six months. This requires an average of 16 active days per month before contingency. At 15 available days per month even the active work exceeds capacity by six days. Confirm real availability and holidays at S01. Training, queue delays and client turnaround affect elapsed time even when unattended.

## Earliest completion path

Move directly to the next authorized card when its inputs pass. D1–D6 are fallback checkpoints. Unused reserve moves forward. The stretch goal is a verified private package in **five months**. With 20 working days per month, the 96 active days leave four days for all non-overlapping delays by day 100. The approved six-month plan allows 24 such days in total. The first four count toward those 24.

| Cumulative active days | Cards | Finish condition |
|---|---|---|
| 1–7 | S01–04 | Log outstanding decisions and resource limits, map interfaces and validate the runtime checklist. |
| 8–16 | S05–08 | Reproduce reference checks for each PDE and measure pilot throughput. |
| 17–32 | S09–12 | Lock authorized splits, qualify labels, reload all models and validate paired timing. |
| 33–39 | S13–16 | Prepare the first report, demonstration and certificate. Request test agreement early when authorized. |
| 40–49 | S17–20 | Recheck the Poisson controller and Schwarz implementation against the new models. |
| 50–65 | S21–24 | Integrate heat and transport. Rehearse all twelve combinations and complete the second report. |
| 66–81 | S25–28 | Freeze only with written conditions and access authority. Complete comparisons, ablations and statistical checks. |
| 82–96 | S29–32 | Replay the frozen results, finish the English report, restore the package and rehearse delivery. |

**First week** — Days 1–2 record the actual calendar, capacity, runtime, client questions and approvals in S01. Days 3–4 check one analytic identity and proposed shifts per family in S02. Day 5 begins the S03 two-producer check. Record a blocker against the affected task and continue only with work whose inputs are available.

**Reduce waiting** — At S08 estimate machine time from measured throughput including retries. Prepare S12 on fixtures after S09 if S10 awaits authorization. During authorized unattended runs, capture logs and draft the corresponding methods and data-quality sections. Keep one writer and one active card. Use fresh output paths and avoid contention during timing runs. Reuse earlier work only after checking scope and rerunning the relevant tests.

**Forecast** — Each week add elapsed working days, remaining active effort and expected unavoidable waiting days. At a forecast above 100 days, show the revised date against the 120-day baseline. Above 120, identify the specific shortfall, defer optional investigations and seek decisions on constraints. Preserve the three families, four methods, reference gates, sealed evaluation and reproduction. Recheck estimates at S08, S11 and S23.

**External timing** — S01 requests clarification of the team description in the brief, the named investigator, early review windows and permission for the final experiment schedule. Aim for written conditions by active day 65 and request a reproduction window in month five with a month-six fallback. If agreement arrives only at the end of M4 and both clocks start together, the 31 active days after S24 must wait until day 81. The projected finish then moves to working day 111, assuming 20 days per month and no other delays. If blocked at S25, use development fixtures to rehearse analysis, documentation and restoration. Leave confirmatory results open and reforecast. If only client witnessing or transfer remains, keep the verified private package and list the outstanding external actions. M7–M8 contain no planned core development.

## Dependencies and decisions

- **Before signature and at kickoff** inventory background IP, the existing prototype and third-party components with licences. Track any required written consent, named investigator, services, target environment, delivery format and project start. Escalate unresolved restrictions before affected use.
- **Before generating the main datasets** S08 measures per-family time, storage and failure rates. S09 proposes sample sizes from precision and budget. Keep the approved bounded benchmark scope until expansions are authorized. Stage 1 records the actual allocation.
- **By Stage 1 acceptance** seek bilateral written conditions recorded in the Stage 1 Acceptance Certificate. Send an initial draft in D1 and revise against baselines at S14. Track the bracketed Stage 3 provision and unavailable parent terms as unresolved. Keep review readiness, owner acceptance and client acceptance separate.
- **Before final access** S25 requires the written conditions, three demonstrated workflows and a sealed analysis plan. A release problem blocks affected tests. Continue independent documentation and reproduction preparation. A changed method after release requires a fresh protocol and independent test arrangement.
- **Before delivery** rehearse the client environment early, confirm recipient and rights, verify all artifacts and arrange a client run or witnessed reproduction. Track service cleanup at delivery subject to authority. Keep publication separate. Obtain prior written client approval for major changes to scope, deliverables or schedule.

## Experiment design for agreement

Use the approved [development benchmarks](../benchmarks/README.md) as candidates. Confirm equations, reference bounds and evaluation grids independently. Test Poisson with variable forcing, coefficient, boundary and geometry, heat with initial and boundary variation and transport with signed velocity, periodic data and length variation. Predeclare valid shifts for each family and isolate parameter extrapolation, coefficient or boundary shifts and domain geometry. Avoid conflating a mesh change with geometry OOD.

1. Split physical instances or trajectories before meshes, windows and patches. Fit preprocessing on training only. Select on validation, calibrate on disjoint data and isolate final ID and OOD references for offline scoring. Exclude all previously exposed development identities, including the seven historical final-role cases. Keep independently checked reference quality gates distinct from system accuracy.
2. Agree physical relative L² norms, denominator floor and near-zero treatment, checkpoint aggregation and failure treatment. Propose per-instance results and worst declared checkpoint for trajectories, plus distributions by stratum. Reference targets are at most 5% ID and 10% OOD. Agree which outputs and aggregation bind before claiming compliance.
3. Pair classical, neural, neural with numerical correction and full hybrid on identical tasks, budgets and timing boundaries. Predeclare repetitions, independent seeds, order balancing, solver tuning and ablations of diagnostic, correction, partition and local initialisation. Study fallback removal only in controlled offline stress tests. Preserve every failure and timeout.
4. Report accepted over queried, inaccurate accepts over accepted and over queried, recovery rates and unrecovered failures. Mark zero-denominator results undefined. Propose 95% binomial intervals for independent case proportions and paired case-level bootstrap intervals for latency differences where supported. Repeats measure timing variation. Use independent cases for statistical sample size. Show raw counts for small strata.
5. Separate data generation, training, calibration, load, transfer, inference, assembly, diagnostic, correction and fallback costs. Include cold and warm timings, synchronisation, memory, median and tail variation. Report fixed plus per-query costs and disclose when no finite break-even exists.

## Review and reuse

Check the [stage coverage matrix](requirements.md) against versioned outputs. A changed generator invalidates affected labels and downstream training checks. A changed model invalidates calibration. A changed runtime invalidates affected timing or replay claims. Recheck affected dependencies and preserve old records.

Use the [December review](../reports/2026-12-08-acceptance.md) to identify reusable tests and failure examples. It covers a small Poisson comparison and same-host replay. Reuse requires a scope match and fresh checks under the new package. Preserve negative results, accepted ADRs and historical task dispositions. Extra architectures, accelerators and larger domains are optional investigations after required evidence is secured.
