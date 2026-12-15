# Source register

## December 2026 planning inputs

- On 14 December the owner confirmed sole development, approved the six-month internal schedule and requested earlier completion where feasible. Five months is a planning estimate. The client schedule remains subject to written agreement.

- Owner-supplied `Project_1_Scientific_Solvers.docx`, reviewed locally on 2026-12-14, SHA256 `380ca7ccc6884f1bbb6049e302b8fa66845a129572008933881a3fc4ee1c8895`. The project description and attached Statement of Work guide the [six-month solo plan](../project/roadmap.md). The start date, signed status, bracketed wording, named parties and services, background IP list and referenced parent agreement terms require confirmation. The private document stays outside the tracked plan.
- IMCE planning example reviewed at local revision `7241a32`. Its plan, operating guide, context and gate examples informed bounded questions, dependencies, coverage checks and evidence revalidation. No project code, policies, staffing model or execution tooling is imported.

The owner-supplied brief and subsequent owner instructions govern planning. Keep private originals outside version control.

## External technical checks
Checked 20 October 2026 using official documentation. These support tool mechanics, not new project scope or proof of the owner's environment.

- [OpenAI: Custom instructions with AGENTS.md](https://developers.openai.com/codex/guides/agents-md). Codex discovers repository instructions; local/global overrides and startup context matter. Keep the root small and verify actual loading on the installed version.
- [Claude Code: project memory](https://code.claude.com/docs/en/memory). `CLAUDE.md` can import the shared file with `@AGENTS.md`; imported text consumes startup context. The baseline deliberately uses this explicit bridge, without relying on inferred native discovery behavior across versions.
- [Conda: environment export](https://docs.conda.io/projects/conda/en/stable/commands/env/export.html). History export records intended requirements, while explicit artifacts serve platform-specific reconstruction. The capture tool retains both separately.
- [conda-forge: channels and MPI guidance](https://conda-forge.org/docs/user/tipsandtricks/). Mixed channels/native MPI choices require care. This does not authorize changing the owner's working channel configuration.
- [DOLFINx 0.11.0: PETSc interfaces](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.fem.petsc.html). High-level LinearProblem accepts an options prefix and exposes solver convergence checks.

## Evidence policy
Maintain exact filenames/versions for supplied sources, URLs and access dates for external references, and machine-generated logs for executions. A planning recommendation must be labeled as such. If a newer agreed task or contract supersedes a source, record the difference rather than silently merging incompatible requirements.
