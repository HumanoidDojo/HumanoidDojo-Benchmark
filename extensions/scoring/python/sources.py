"""Verified access to existing scoring code; no algorithm patches or downloads."""
import hashlib
import json
from pathlib import Path
import tempfile

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
_main_workspace = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked_source(row, root=REPO):
    source = (root / row['source']).resolve(strict=True)
    if not source.is_relative_to(root.resolve()):
        raise ValueError('Scoring source escapes repository: ' + row['source'])
    data = source.read_bytes()
    if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
        raise ValueError('Scoring source identity mismatch: ' + row['source'])
    return data


def main_sources():
    lock = json.loads((PACKAGE / 'current-source-lock.json').read_text())
    # Check that the active installer still selects these exact scoring files.
    # The independent lock must not silently follow a different rubric revision.
    installation = json.loads((REPO / lock['installation_manifest']).read_text())
    selected = {row['source']: row for row in installation['code_files']}
    for row in lock['files']:
        if row['source'].startswith('runtime/'):
            entry = selected.get(row['source'])
            if entry is None or any(entry[key] != row[key] for key in ('bytes', 'sha256')):
                raise ValueError('Active installer scoring selection differs from current-source-lock.json')
        checked_source(row)
    return lock


def prepare_main():
    """Materialize the installer's unchanged code in one import namespace."""
    global _main_workspace
    lock = main_sources()
    if _main_workspace is None:
        workspace = tempfile.TemporaryDirectory(prefix='dojo-scoring-main-')
        try:
            for row in lock['files']:
                relative = Path(row['path'])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Invalid scoring destination: ' + row['path'])
                target = Path(workspace.name) / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(checked_source(row))
        except BaseException:
            workspace.cleanup()
            raise
        _main_workspace = workspace
    return Path(_main_workspace.name)


def fivefinger_sources():
    lock = json.loads((PACKAGE / 'source-lock.json').read_text())
    rows = [row for row in lock['files'] if row['path'].startswith('vendor/fivefinger/')]
    missing = []
    for row in rows:
        path = PACKAGE / row['path']
        if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            missing.append(row['path'])
    if missing:
        raise ValueError('Frozen fivefinger scoring sources are missing or changed; '
                         'restore the exact source-lock.json identities before scoring: ' + ', '.join(missing))
    return PACKAGE / 'vendor/fivefinger'


def gripper_sources():
    """Historical gripper scorer and archive finalizer, independently verified."""
    lock = json.loads((PACKAGE / 'source-lock.json').read_text())
    rows = [row for row in lock['files'] if row['path'].startswith('vendor/full40/')
            and (row['path'].endswith('.py') and Path(row['path']).name != 'task_registry.py'
                 or '/configs/' in row['path'])]
    for row in rows:
        path = PACKAGE / row['path']
        if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Original gripper stage scorer identity mismatch: ' + row['path'])
    restored = json.loads((PACKAGE / 'restored-sources.json').read_text())
    for name in ('vendor/gripper/replay_batch.py', 'vendor/gripper/scorer-pins.json'):
        row = next(row for row in restored['files'] if row['path'] == name)
        path = PACKAGE / name
        if path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError('Original gripper archive finalizer identity mismatch: ' + name)
    pins = json.loads((PACKAGE / 'vendor/gripper/scorer-pins.json').read_text())
    for row in rows:
        original = 'robocasa-tools/' + row['path'].removeprefix('vendor/full40/')
        if original in pins and pins[original] != row['sha256']:
            raise ValueError('Gripper archive scorer pin conflicts with original source lock')
    return PACKAGE / 'vendor/full40'


def availability(suite, variant=None):
    if variant is not None and suite not in ('dex', 'tac'):
        raise ValueError('--variant applies only to Dex or Tac')
    if suite in ('main', 'full40'):
        lock = main_sources()
        return dict(suite=suite, available=True, protocol=lock['protocol'],
                    source_lock_sha256=digest(PACKAGE / 'current-source-lock.json'),
                    source_files=len(lock['files']), runtime_validated=False,
                    scope='source identity check only; stage evidence replay, not terminal-only outcomes')
    if suite in ('fivefinger', 'dex') or (suite == 'tac' and variant == 'fivefinger'):
        if suite == 'dex' and variant not in (None, 'fivefinger'):
            return dict(suite=suite, available=False, reason='Dex uses the fivefinger protocol, not gripper')
        try:
            fivefinger_sources()
        except ValueError as error:
            return dict(suite=suite, available=False, reason=str(error))
        return dict(suite=suite, available=True, runtime_validated=False,
                    source_lock_sha256=digest(PACKAGE / 'source-lock.json'),
                    scope='source identity check only; frozen S01-S04 lossless-physics contract',
                    variant='fivefinger', covered_tasks=4, suite_tasks=8 if suite == 'tac' else 4,
                    runtime_requirements=['mujoco==3.3.1', 'numpy==2.2.5', 'scipy==1.15.3',
                                          'zstandard==0.25.0', 'explicitly built native snapshot reader'])
    if suite == 'tac':
        if variant == 'gripper':
            gripper_sources()
            main_sources()  # Current public/runtime ID translation, not current scoring rules.
            return dict(suite=suite, variant=variant, available=True, runtime_validated=False,
                        covered_tasks=4, suite_tasks=8,
                        protocol='gripper-archive-phase-completion-v1-20261203',
                        source_lock_sha256=digest(PACKAGE / 'source-lock.json'),
                        protocol_binding_sha256=digest(PACKAGE / 'gripper-protocol.json'),
                        scope='Original gripper observer-event stage scoring only; original terminal outcome stays separate')
        return dict(suite=suite, available=False,
                    reason='Select --variant fivefinger for the locked S01-S04 subset (4/8 Tac tasks). '
                           'Select --variant gripper for the independently pinned four gripper tasks. '
                           'Each variant has its own original protocol; neither is a whole-suite certification.')
    if suite == 'real':
        return dict(suite=suite, available=False,
                    reason='The four Real task success protocols and actual hardware trials are required; '
                           'offline or simulated scores cannot certify Real acceptance.')
    raise ValueError('Unknown scoring suite: ' + str(suite))
