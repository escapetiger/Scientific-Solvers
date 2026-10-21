#!/usr/bin/env python3
"""Capture local environment evidence without installing or changing packages.

Raw exports stay private: they may contain machine paths or package URLs.
Package metadata is not a replacement for import, ABI, numerical or GPU tests.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def run_command(argv: list[str], timeout: int = 120) -> dict[str, object]:
    try:
        env = dict(os.environ)
        env.update({'CONDA_OFFLINE': 'true', 'PIP_NO_INDEX': '1',
                    'PIP_DISABLE_PIP_VERSION_CHECK': '1'})
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout,
                              check=False, env=env)
        return {'command': argv, 'returncode': proc.returncode,
                'stdout': proc.stdout, 'stderr': proc.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'command': argv, 'returncode': None, 'stdout': '',
                'stderr': f'{type(exc).__name__}: {exc}'}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='A NEW private directory.')
    parser.add_argument('--expected-env', default='scientific-solvers')
    args = parser.parse_args()
    prefix = Path(sys.prefix).resolve()
    active = os.environ.get('CONDA_PREFIX')
    if not active or Path(active).resolve() != prefix:
        parser.error('Activate the Conda environment and use its Python; CONDA_PREFIX does not match.')
    env_name = os.environ.get('CONDA_DEFAULT_ENV', '')
    if args.expected_env not in (env_name, prefix.name):
        parser.error(f'Expected environment {args.expected_env!r}; found {env_name!r}.')
    conda = os.environ.get('CONDA_EXE') or shutil.which('conda')
    if not conda:
        parser.error('A Conda executable was not found. No output was written.')
    output = args.output.expanduser().resolve()
    if output.exists():
        parser.error('Output already exists; use a new directory to preserve previous evidence.')
    output.mkdir(parents=True, mode=0o700)
    output.chmod(0o700)
    commands = {
        'conda-version.txt': [conda, '--version'],
        'conda-packages.json': [conda, 'list', '--prefix', str(prefix), '--json'],
        'conda-explicit.raw.txt': [conda, 'list', '--prefix', str(prefix), '--explicit'],
        'environment-history.raw.yml': [conda, 'env', 'export', '--prefix', str(prefix), '--from-history'],
        'environment-full.raw.yml': [conda, 'env', 'export', '--prefix', str(prefix)],
        'pip-freeze.raw.txt': [sys.executable, '-m', 'pip', 'freeze', '--all'],
        'pip-list.json': [sys.executable, '-m', 'pip', 'list', '--format=json'],
    }
    results = {}
    for filename, argv in commands.items():
        result = run_command(argv)
        results[filename] = result
        path = output / filename
        path.write_text(str(result['stdout']), encoding='utf-8')
        path.chmod(0o600)
    versions = {}
    for name in ('numpy', 'scipy', 'fenics-dolfinx', 'fenics-basix', 'fenics-ufl',
                 'mpi4py', 'petsc4py', 'torch', 'jax', 'deepxde', 'pytest', 'ruff'):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    git_head = run_command(['git', 'rev-parse', 'HEAD'], timeout=10)
    git_status = run_command(['git', 'status', '--short'], timeout=10)
    failures = [name for name, result in results.items() if result['returncode'] != 0]
    record = {
        'captured_at_utc': dt.datetime.now(dt.timezone.utc).isoformat(),
        'status': 'COMPLETE' if not failures else 'PARTIAL',
        'failed_exports': failures,
        'evidence_type': 'Local metadata capture; no numerical verification or package changes.',
        'python': sys.version, 'python_executable': sys.executable,
        'conda_prefix': str(prefix), 'platform': platform.platform(),
        'machine': platform.machine(), 'distribution_versions': versions,
        'git_head': git_head, 'git_status': git_status,
        'privacy': 'Raw artifacts may include private paths/URLs. Inspect before sharing.',
    }
    for filename, value in (('capture-report.json', record), ('command-results.json', results)):
        path = output / filename
        path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        path.chmod(0o600)
    print(f"{record['status']}: private snapshot written to {output}")
    print('No package changes were made. Do not replay pip freeze over Conda-managed binaries.')
    if failures:
        print('Failed exports: ' + ', '.join(failures), file=sys.stderr)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
