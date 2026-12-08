# Source and reviewed-evidence delivery inventory

The December [acceptance record](../reports/2026-12-08-acceptance.md) identifies
the approved local scope and updated notice inventory. Backup04 uses a Git
archive of the reviewed source commit. Its detached receipt is recorded in
`docs/delivery/verification-2026-12-08.json`. The October manifest and receipt
below still describe the exact bytes in backup03.

## October 2026 snapshot

Backup identifier: `t008-source-evidence-2026-10-22-03`.
This is a local source/documentation/evidence package for owner review, not a
publication, rights grant, scientific acceptance or complete model/data release.
T008 remains Blocked. Its repository base is main at
ba39981a7b1670abb5b742af7b6b07194c3e9286; the inventory records the exact dirty
working-tree selection, including untracked implementation files. No commit is
invented for these contents.

## Current manifest and detached verification

[inventory.json](inventory.json) lists every selected payload path, byte size,
SHA256, role and Git status, plus the selection/exclusion policy and changes from
backup02. The new private destination is `.local/t008-backup-03/`; archive name
is `delivery-source-evidence.tar.gz`. Existing backups01/02 are historical private
source/model/data snapshots and remain untouched. Their private experiment entries
are not carried forward as active delivery files.

`docs/delivery/verification.json` is the detached result, mirrored as
`verification.json` beside the archive. It records actual inventory/archive/tree
hashes, counts and independent verification outcomes. Before that receipt says
PASS for the exact manifest/archive hashes, completeness has not been established.
The archive is complete only for the declared source/evidence payload, not for
excluded private models/data, a clean machine or license-cleared distribution.

The manifest and receipt are envelope metadata, excluded from their own payload
hash set to avoid circular hashes. The manifest itself is included in the archive
at docs/delivery/inventory.json and checked separately. The receipt is detached,
not inside the archive it hashes. All other current repository source, tests,
scripts, configuration, approved specifications and documentation are selected.
This page and the owning task/status records are finalized before the payload is
captured. Only detached metadata receives post-verification results, preventing
another stale source/documentation snapshot.

## Reviewed evidence and exclusions

[evidence-index.json](evidence/evidence-index.json) identifies the only selected
experiment-derived evidence copies: two text test logs, numerical/hash comparisons,
an aggregate reconstruction record, aggregate method comparison and six-package
license metadata sample. Each has its source-evidence identity/hash and content
review scope. No scientific tests or training are rerun by inventory generation.
Recorded CPU reconstruction results remain126 core passes,31 numerical passes and
one CUDA-only skip. Numerical fields, instance labels and model tensors are absent.
This selection review is not owner approval of distribution rights.

All .local experiment directories, installed environments/caches, raw environment
snapshots, Git objects, credentials, private URLs, unapproved datasets and weights,
old backup archives and generated build binaries are excluded. Raw historical
evidence remains private; references and aggregate/hash evidence do not grant
access to withheld artifacts. The existing public Conda declarations and reviewed
CPU pip supplement are source inputs, not private environment snapshot contents.

## Verification procedure and commands

Private packaging helpers are new task utilities outside the implementation;
they do not modify source, install packages, train models or alter environments.
The builder and verifier use separate implementations. The verifier independently
enumerates the current repository selection, staged delivery tree, archive members
and fresh restoration; rejects unsafe paths, symlinks, duplicates and extra files;
and checks every size/SHA256 using streamed reads. It checks the manifest's own
hash separately, required source/config/benchmark/reconstruction coverage, reviewed
evidence origins and original implementation/ADR/snapshot/backup preservation.
Every actual file must be represented and every manifest entry must exist.

```sh
python -B .local/t008-backup-03/prepare_evidence.py
python -B .local/t008-backup-03/build_inventory.py
python -B .local/t008-backup-03/verify_inventory.py
python scripts/check_context.py
git diff --check
```

These output paths are exclusive/new, not instructions to overwrite an existing
backup. The verification receipt records executed results. A future payload edit
requires another new snapshot and verification, not mutation of this archive.
Final owner decisions remain the unmet5% neural development target, bounded
statistical/platform coverage, code/data/model ownership and third-party notices/
distribution permissions. No project license is selected. Host CUDA runtime
origin/rights and CUDA-free/GPU reconstruction remain separate unresolved limits.
