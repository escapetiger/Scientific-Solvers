# ADR-0012 · Select one workbench language

**Accepted** on 18 December 2026 in Asia/Shanghai by Codex under [internal delegation](../../development/workflow.md#codex-delegation). The owner clarified that the workbench should display Chinese or English at any one time. Codex selected the initial language, preference migration and implementation. This supersedes the paired layout and default in [ADR-0011](ADR-0011-bilingual-workbench.md). Its local translations, separation from scientific state and file compatibility still apply.

## Decision

Use one selected language for the four workspaces, page title, navigation, controls, accessible labels, help, progress, diagnostics and plot captions. Keep two recognizable language buttons in the header. Start in Simplified Chinese and respect a saved English preference. Interpret the former paired choice as Chinese. Use the existing browser storage key, with an in-memory selection for this page if storage is unavailable.

Switch in place. Keep each active form, choice, running task and viewport. Use explicit native menu values. Preserve names given by the user, file paths, mathematical symbols and model identities. Localize the accompanying descriptions. Keep the two search vocabularies available. Format exported figures in the selected language. Preserve all numerical values, machine-readable columns and serialized configurations.

## Consequences and review

The local message catalogue remains keyed by English source strings and formats. Unknown diagnostics retain their original wording. Changes to source labels require a matching translation and single-language checks. The browser needs fonts with Chinese glyphs. No language service, new dependency or API field is required.

Codex reviewed the display and accepted this decision under the internal delegation. See [usage](../../workspaces.md#language-and-search) and the [implementation, review and evidence record](../../tasks/language.md) for the actual test results. This internal presentation decision has no effect on scientific validation or access permissions.
