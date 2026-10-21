# Implementation roadmap

Planning window: November 2026–June 2027, following the supplied October Statement of Work. Dates are planning targets, not evidence of completion or a guarantee of available staffing. The immediate executable queue is [the task list](../tasks/README.md).

| Period / gate | Work | Exit evidence |
|---|---|---|
| Start now; G0 | Adopt shared context; capture the already working environment; create or complete minimal package/testing/CI | Verified context routing, observed environment record, clean core install and import, recorded commands |
| Nov–Dec; G1 | Poisson FEniCSx adapter and tested result contracts; early specifications for all three classes | Continuous-reference convergence, explicit status behavior, contract tests and runnable example |
| Dec–Jan; G2/G3 | Reference generation for elliptic/parabolic/hyperbolic tasks; splits; first neural model | Regenerable data, reference-accuracy evidence, replayable training/inference/checkpoints |
| Feb–Mar; G4/G5 | Reliability calibration, bounded correction/fallback and domain-decomposition coupling | Query-time-only decisions, failure tests, interface/iteration behavior, cost traces |
| Apr–May; G6 | Four-way comparison, OOD, ablation and repeated-query cost experiments | Frozen protocol, scripts-to-tables traceability, failures and variability reported |
| May–Jun; G7 | Reproduction, review, model/data/code/document handoff | Clean reconstruction, delivery inventory, known limits and English final report |

The supplied plan includes end-February and end-April reviews. Integrate continuously; do not postpone tests until the final period. Reserve capacity for reference verification and reproduction before adding breadth.

## Critical path and decisions
T000 → T001 → T002 → T003 → T004 → T005 → T006 → T007 → T008. Some reference/data work can proceed in parallel after interfaces settle, but two agents must not write the same worktree concurrently.

A failed gate triggers a bounded correction or re-plan, not a silent reduction of scope or test rigor. The existing single-process FEniCSx smoke test avoids a needless installation detour; it does not replace T002 convergence evidence. The first classical slice now uses FEniCSx, not an additional mandatory finite-difference implementation.

## Scaling the process
Start with one owner and alternating agent implementation/review. Module ownership, peer approvals and release coordination grow with actual contributors, not hypothetical staffing. Keep one task queue and one decision store; do not deploy a task platform, distributed agent controller, or database merely to manage the first milestones.
