# Context: engineering baseline

Read [current state](../STATUS.md), [environment](../development/environment.md), [commands](../COMMANDS.md), and the assigned task. Inspect this repository only: status, metadata, current files, CI and ignore rules. The personal independent repository and working Conda/FEniCSx environment already exist; do not repeat their creation.

Keep packaging, module imports, lint/testing and CI minimal. Create source directories only when code needs them. Do not add uv, auto-generated large architecture trees, mandatory FEM/ML imports, or unrelated project dependencies. No license/publication decisions or automatic tool installs.

A setup task must distinguish verified local facts from intended CI configuration. Check core import in a fresh subprocess to avoid contamination from the test runner. Confirm optional scientific frameworks are absent from that process's imported modules. A configured workflow is not a successful remote run.

Update command availability after execution, not before. Evidence: clean installation when authorized, package import, actual lint/test outputs, context-link check, environment-change diff, and untested platforms. Proposed package names and a static checker are decisions to record, not capabilities to invent.
