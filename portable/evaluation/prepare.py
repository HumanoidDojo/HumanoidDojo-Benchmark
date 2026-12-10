"""Extract and verify selected frozen task resources outside all source trees."""
import copy
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile

from core import read, write, verify, sha


def prepare(local, public_tasks):
    bundle = Path(local['scene_bundle']).resolve(strict=True)
    workspace = Path(local['workspace']).resolve()
    reference = Path(local['reference_runtime']).resolve(strict=True)
    if any(workspace == p or workspace.is_relative_to(p) or p.is_relative_to(workspace) for p in (bundle, reference)):
        raise ValueError('workspace must be disjoint from reference_runtime and scene_bundle')
    numbering = read(bundle/'task-numbering.json')
    mapping = numbering['public_to_runtime']
    unknown = set(public_tasks)-mapping.keys()
    if unknown:
        raise ValueError('Unknown public tasks: ' + ', '.join(sorted(unknown)))
    selected = {mapping[t] for t in public_tasks}
    rows = read(bundle/'resources/scene-files.json')['files']
    wanted = {r['path']: r for r in rows if r['path'].split('/')[0] in selected}
    target = workspace/'scenes'
    workspace.mkdir(parents=True, exist_ok=True)
    # Recheck prepared tasks instead of trusting an old receipt or overwriting files.
    missing = set()
    for name, row in wanted.items():
        dest = target/name
        if dest.exists():
            verify(dest, row)
        else:
            missing.add(name)
    if missing:
        archive = bundle/'resources/full40.tar.zst'
        verify(archive, read(bundle/'scene-archive.json'))
        stage = Path(tempfile.mkdtemp(prefix='.prepare-', dir=workspace))
        child = subprocess.Popen(['zstd', '--decompress', '--long=30', '--stdout', str(archive)],
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        seen = set()
        try:
            with tarfile.open(fileobj=child.stdout, mode='r|') as tar:
                for member in tar:
                    path = PurePosixPath(member.name)
                    if path.is_absolute() or '..' in path.parts or not path.parts or path.parts[0] != 'full40':
                        raise ValueError('Unsafe scene archive path')
                    if member.isdir():
                        continue
                    rel = path.relative_to('full40').as_posix()
                    if rel not in missing:
                        continue
                    if not member.isfile() or rel in seen or member.size != wanted[rel]['bytes']:
                        raise ValueError('Unexpected scene archive member: ' + rel)
                    dest = stage/rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, dest.open('xb') as out:
                        shutil.copyfileobj(source, out, 8 << 20)
                    verify(dest, wanted[rel])
                    seen.add(rel)
            if child.wait() or seen != missing:
                raise ValueError('Incomplete frozen scene archive extraction')
            for rel in sorted(seen):
                dest = target/rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.exists():
                    raise ValueError('Scene destination changed concurrently: ' + str(dest))
                (stage/rel).rename(dest)
        finally:
            child.stdout.close()
            if child.poll() is None:
                child.terminate()
                child.wait()
            shutil.rmtree(stage)
    original = read(bundle/'assets-manifest.json')
    tasks = {}
    for internal in sorted(selected):
        spec = copy.deepcopy(original['tasks'][internal])
        folder = target/internal
        spec['model'] = str(folder/'model.mjb')
        for i, case in enumerate(spec['cases']):
            case['path'] = str(folder/f'initial-{i:02d}.npz')
            case['manifest'] = str(folder/f'initial-{i:02d}.json')
        tasks[internal] = spec
    previous = workspace/'assets-manifest.json'
    if previous.is_file():
        tasks = {**read(previous)['tasks'], **tasks}
    write(previous, dict(protocol=original['protocol'], tasks=tasks))
    receipt = dict(schema='humanoiddojo-eval-preparation-v1', status='passed',
                   public_tasks=sorted(public_tasks), internal_tasks=sorted(selected),
                   task_numbering_sha256=sha(bundle/'task-numbering.json'),
                   source_assets_manifest_sha256=sha(bundle/'assets-manifest.json'),
                   frozen_files_verified=len(wanted), frozen_bytes=sum(r['bytes'] for r in wanted.values()))
    write(workspace/'preparation.json', receipt)
    return receipt
