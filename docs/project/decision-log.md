# Project decisions and review calendar

**S01 · 14 December 2026 · Internal working record · R11 and R12**

Local development started on 14 December at the owner's request. The owner confirmed one developer, six development months and an earlier finish where feasible. **The contractual Project Start Date is OPEN.** No client request below has been sent. This snapshot records questions for the owner to resolve with the client. A later answer needs a dated source, affected IDs, changed constraints and a check of downstream work.

## Evidence key

- **B** refers to the [registered client brief](../references/sources.md) reviewed on 14 December 2026. Numbers identify zero-based paragraphs in document order in `word/document.xml`, including headings. The private original remains outside the journal.
- **O** refers to the owner's 14 December 2026 instructions in the same register and the request to start work. **P** indicates the [internal plan](roadmap.md) and [work estimates](../../research/plan.toml) derived from O. Estimates and proposals express no client commitment.
- **V** identifies the [bounded benchmark approval of 21 October](../benchmarks/README.md) and [pilot limits](../benchmarks/dataset-protocol.md). **H** identifies the [8 December rights review](../reports/2026-12-08-acceptance.md), [runtime record](../development/reconstruction.md) and [9 December transfer review](../delivery/README.md). Historical evidence is limited to the reviewed artifacts.

## Review windows

The three rows follow B12–18, B36, B43–47 and O/P. Active days count sequential work from S01 with no waiting. D months include planned reserve. M months run from the contractual start.

| Review | Internal package | Formal window | Date | Pending action and blocked work |
|---|---|---|---|---|
| G1 | S16 · day 39 · D3 | End of M4 | OPEN | Request an early midterm slot, interim report review and Stage 1 certificate. S16 cannot record client disposition yet. |
| G2 | S24 · day 65 · D4 | End of M6 | OPEN | Request the hybrid demonstration and second report review on readiness. S24 cannot record client disposition yet. |
| G3 | S32 · day 96 · D6 | End of M8 | OPEN | Request final review after reproduction and restore, aiming for D5 with D6 fallback. S32 cannot claim delivery or external acceptance yet. |

| ID | Source | Status and request | Affected work while open |
|---|---|---|---|
| A1 | B12, B36, B47, O | OPEN · Obtain the effective agreement, signature status, dated start notice, month-end rule, time zone and business-day calendar from the parties. | S16, S24 and S32 calendar dates and formal deadlines. Verify each month end against that source before scheduling. |
| A2 | B41, B47, O | OPEN · The brief describes two professors, two associate professors, a postdoc and four graduate students. One developer handles implementation here. Clarify who covers direction, review and delivery, whether staffing wording needs amendment and who the investigator is. The name is blank and replacements require prior written consent. | S16 staffing representations and any affected role change. No investigator or substitute is designated here. |
| A3 | B13–18, B47, O | OPEN · Request early reviews and permission for earlier confirmatory work. Obtain prior written approval for any major scope, deliverable or schedule change. | S25 early testing and any affected change. The three formal windows stand unless changed in writing. |
| A4 | B26, B49–53, O, P, V | OPEN · Seek feedback on the [initial test conditions](test-conditions.md) in D1 when authorized. Revise at S14 on days 35–36. Obtain bilateral writing by Stage 1 acceptance and record it in its certificate. Seek agreement by day 65 or earlier if acceptance comes first. | S16 certificate record and S25 release. Separate final access authority is also required. Resolve the bracketed Stage 3 sentence and parent §3.6.2(a) before interpreting a missed target at S32. |
| A5 | B20–25, B46, O, P, H | OPEN · Ask for the agreed operating system, CPU/GPU, memory, network limits, drivers, precision, install permissions and reproduction tolerances. Request a client run or witnessed replay in D5 with D6 fallback. | S04 target qualification, S14 timing terms and S29 reconstruction and witness record. Historical Linux x86_64 CPU replay covers one host only. S29 needs reconstruction authority. |
| A6 | B5–11, B19–25 | OPEN · Obtain parent §6.2, recipient, packaging, channel, receipt and deviation process. The brief mentions specific written deviations within ten business days of delivery and operational or commercial use. Record actual events and refer interpretation to the parties. | S16 and S24 formal submissions, S31 packaging and S32 delivery and disposition. No receipt or acceptance clock is asserted. |

## Capacity and acceleration

| ID | Source | Status and request | Affected work while open |
|---|---|---|---|
| C1 | O, P, B36 | OPEN · Confirm holidays and actual days available each month. The forecast assumes 20 working days per month. | S08, S11 and S23 reforecasts and any fixed finish promise. Six months at 16 days leave zero reserve. At 15 days the shortfall is six days. |
| C2 | O, B33–34, V | OPEN · S01 reserves only local document checks. Daily scientific job allowance here is 0 CPU-hours, 0 GPU-hours, 0 GiB of generated data and zero external spend. Request daily CPU core-hours, GPU device-hours, scratch growth in GiB/day, retained GiB including backups and queue windows for later work. No dedicated purchase is planned. | S08 needs bounded local allowances for the pilot and a separate training budget. S09 cannot size production until throughput and quotas are known. S10 generation and S11 training need separate scope and compute approvals. |
| C3 | B31, B33, O | OPEN · Confirm institutional hosts, named primary and backup GPU services, permitted users and cleanup evidence. No client data is expected. Exclude it from such services. Obtain §10.8 handling terms if supplied. | S08 onward for affected remote work or client data. S32 must reconcile service copies of code, data and models and authorized removal at Stage 3 delivery. No service is selected or cleanup executed. |

V limits a development probe to 8 Poisson cases in 60 s, 2 heat cases in 60 s and 8 transport trajectories in 10 s. These are batch ceilings. Measure failed attempts, retries, peak scratch, retained bytes and elapsed time before proposing daily loads. Stop at a cap or evidence of a quality problem.

**Schedule sensitivity from O/P and B26.** The 96 planned active days leave 4 working days of total delay by day 100 and 24 by day 120. After S24, 31 active days remain. With no subsequent delays, all S25 prerequisites must be available by the end of working day 69 for the stretch goal or day 89 for the baseline. If both clocks align and M4 ends on working day 80, release then moves the earliest finish to day 111. These examples assign no calendar dates. Rehearse on development fixtures during a delay and keep final results open.

## Rights and inventory

| ID | Source | Status and request | Affected work while open |
|---|---|---|---|
| I1 | B6–11, B27–28, H | OPEN · List the pre-existing toolbox, tests, reports and scripts, pilot data, model weights and generation records separately from new work. Obtain provenance, owner and permitted uses for each. The contractor background list is blank. | Before signature and affected reuse. S04 inventories dependencies and S31 reconciles the actual payload. The earlier source archive excluded private weights and data. |
| I2 | B28, B39, H | OPEN · Reconcile the pre-signature component and licence list. Historical entries include DOLFINx, PETSc, OpenMPI, NumPy and PyTorch across 425 native records and seven supplementary wheels. Resolve missing libptscotch metadata, host CUDA runtime 13.3.29 and actual notices. Obtain required prior written consent under §§4.2.11 and 10.1.4 for components imposing project IP disclosure or licensing. | S04 affected component use, S29 target replay and S31 bundling. Metadata counts establish no distribution rights. |
| I3 | B5–11, B30, H | OPEN · Request parent §10.2, intended client or affiliate, evidence of the full payment condition described in the brief, and artifact-specific permissions. Inventory A source and runtime, B trained models, C benchmarks, D guides, E interim reports and F English report with provenance, hashes, notices and exclusions. | S31 rights verification and S32 external transfer. No payment, assignment, licence or transfer authorization is inferred. |
| I4 | B32, O | OPEN · Obtain §9 and a publication decision before external release. Track the stated 30-day advance draft, confidentiality removals and possible single patent delay up to 60 days. Refer any silence provision to the parties. | Publication and open-source release remain separate from S32 private delivery. No public release or licence selection is authorized. |

Once S01 is accepted internally, S02 can check the mathematics and S04 can inventory the local runtime in sequence. Neither needs a contractual calendar date. Track replies before the specific affected action in each row.
