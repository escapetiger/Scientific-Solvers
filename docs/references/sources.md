# Source register

This register identifies the basis of the baseline. It is not a request to load every source at startup. Original private documents are retained in the owner's planning materials, not copied into active agent instructions.

## Supplied project sources
- **Scientific_Solvers_任务书_中文版(2).docx**, 15 October 2026, version 1: three PDE classes (elliptic/parabolic/hyperbolic), domain-decomposition hybrid research, November–June phases, model/data/code/doc/report deliverables and reference accuracy targets. Its English companion **Scientific_Solvers_英文版_带附录.docx** states the same three-class direction. Signed-contract status was not verified.
- **Scientific_Solvers_Targets_en.docx / _zh.docx** and **Scientific_Solvers_Sber_Clarification.docx**: earlier research-core scope, two or two-to-three classes, runtime reliability/correction/fallback, scientific comparisons and lifecycle-cost reporting. Do not use their smaller count to silently replace the later three-class plan.
- **Scientific_Solvers_Architecture_Research_Report(1).docx**: mathematical vocabulary, responsibility boundaries, independent branches, analysis/policy separation and incremental implementation. Source-code observations in that report are historical design context, not authorization to import other repositories.
- **Review Scientific Solvers Codex Context Pack v11.md**: authority/routing/ADR issues, online-versus-offline evaluation warning and bootstrap suggestions. Its proposed version downgrade, universal FAIL action and Accepted ADR draft were not adopted blindly.
- **Scientific_Solvers_Codex_Context_v13.zip**: previous development/context baseline, audited and replaced rather than appended to. Old reference copies contained conflicting uv, repository-reuse and source-scope instructions.
- **Owner conversation and installation log**, 20 October 2026: personal standalone project; Codex/Claude use; separate statuses/results; current Conda/Python/FEniCSx configuration and owner-reported smoke-test successes. Exact installed snapshot must be generated locally.

## External technical checks
Checked 20 October 2026 using official documentation. These support tool mechanics, not new project scope or proof of the owner's environment.

- [OpenAI: Custom instructions with AGENTS.md](https://developers.openai.com/codex/guides/agents-md). Codex discovers repository instructions; local/global overrides and startup context matter. Keep the root small and verify actual loading on the installed version.
- [Claude Code: project memory](https://code.claude.com/docs/en/memory). `CLAUDE.md` can import the shared file with `@AGENTS.md`; imported text consumes startup context. The baseline deliberately uses this explicit bridge, without relying on inferred native discovery behavior across versions.
- [Conda: environment export](https://docs.conda.io/projects/conda/en/stable/commands/env/export.html). History export records intended requirements, while explicit artifacts serve platform-specific reconstruction. The capture tool retains both separately.
- [conda-forge: channels and MPI guidance](https://conda-forge.org/docs/user/tipsandtricks/). Mixed channels/native MPI choices require care. This does not authorize changing the owner's working channel configuration.
- [DOLFINx 0.11.0: PETSc interfaces](https://docs.fenicsproject.org/dolfinx/v0.11.0/python/generated/dolfinx.fem.petsc.html). High-level LinearProblem accepts an options prefix and exposes solver convergence checks. The supplied local validation utility follows this API; it was not PDE-executed by the package editor.

## Evidence policy
Maintain exact filenames/versions for supplied sources, URLs and access dates for external references, and machine-generated logs for executions. A planning recommendation must be labeled as such. If a newer agreed task or contract supersedes a source, record the difference rather than silently merging incompatible requirements.
