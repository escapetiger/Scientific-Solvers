# ADR-0011 · English and Simplified Chinese in the workbench

**Accepted** on 17 December 2026 in Asia/Shanghai by Codex under the [development delegation](../../development/workflow.md#codex-delegation). The owner requested a paired display to make the four workspaces easier to understand. Codex selected the default, switch, storage and rendering details.

## Scope

This supersedes the English-only browser presentation in [ADR-0005](ADR-0005-pdebench-scope.md) and [ADR-0008](ADR-0008-basics-and-methods.md). The four responsibilities, transfers, evaluation boundaries and versioned formats in [ADR-0010](ADR-0010-workspaces.md) stand. Repository prose, code, keys and tests stay in English. The two Chinese message resources contain user-facing display data.

## Decision

1. Show English and Simplified Chinese together by default. Keep the English terminology that appears in the documentation, configuration and scientific literature. Switching to English updates visible labels, accessible names and chart captions in place. Persist only the display choice in browser storage when possible. Each new page can use the default if storage is blocked.
2. Keep authored text in the bundled web assets. Use complete English messages and a bounded set of variable formats. Pair plain text with a language-tagged companion, set the display label on native options, and preserve literal user data. Keep mathematical expressions, numerical values, library names, filenames, identifiers and unknown diagnostics intact. Use the Chinese names and descriptions to extend equation search. Avoid external calls, fonts and runtime translation dependencies.
3. Keep forms, calculations, local drafts and stored records independent of the display. Render comparison figures in the selected mode. Preserve the Python, HTTP and file contracts, including machine-readable table headers, array values, model hashes and experiment identities.

## Consequences and checks

The web assets are larger and English wording changes can break a lookup. Update the catalogue and a graphical regression when a new workflow or diagnostic is added. Use the [command registry](../../COMMANDS.md) for catalogue checks, cross-workspace tests, storage and English checks. The browser needs a local font with Chinese glyphs. Unrecognized diagnostic text remains readable in its original form.

Codex reviewed the implementation separately from the design choice. The [task record](../../tasks/bilingual.md) identifies the exact submission, test outcomes and remaining limits. The [user guide](../../workspaces.md#language-and-search) describes the switch and the effects on exported figures.
