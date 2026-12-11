"""Prepare unchanged Real software in a private tree; never connect hardware."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

REPO = Path(__file__).resolve().parents[2]
SOURCE = REPO / 'benchmark/sources/models/Psi0'
BUNDLED = REPO / 'runtime/suites/real'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def overlaps(a, b):
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def prepare(output, source=SOURCE, sonic_source=None, simple_source=None):
    source = Path(source).expanduser().resolve(strict=True)
    output = Path(output).expanduser().resolve()
    calibration = REPO / 'resources/real'
    provenance = json.loads((calibration / 'provenance.json').read_text())
    if sonic_source is None or simple_source is None:
        frozen = json.loads((BUNDLED/'provenance.json').read_text())
        for row in frozen['files']:
            relative = PurePosixPath(row['path'])
            if relative.is_absolute() or '..' in relative.parts or '\\' in str(relative):
                raise ValueError('Unsafe bundled software resource path')
            path = BUNDLED/relative
            if path.is_symlink() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
                raise ValueError('Bundled original Real software differs: '+str(relative))
        sonic_source = sonic_source or BUNDLED/'GR00T-WholeBodyControl'
        simple_source = simple_source or BUNDLED/'SIMPLE'
    resources = {}
    for name, value, marker in (
        ('GR00T-WholeBodyControl', sonic_source, 'psi_rtc_sonic_client.py'),
        ('SIMPLE', simple_source, 'src/simple/teleop/pico/streaming.py'),
    ):
        if value is None:
            continue
        path = Path(value).expanduser().resolve(strict=True)
        if not path.is_dir() or not (path / marker).is_file():
            raise ValueError('Incomplete '+name+' source: '+str(path))
        resources[name] = path
    if output.exists() or any(overlaps(output, p) for p in (source, calibration.resolve(), *resources.values())):
        raise ValueError('Output must be new and separate from source and resources')
    assets = []
    for row in provenance['files']:
        relative = PurePosixPath(row['path'])
        if relative.is_absolute() or len(relative.parts) != 1 or relative.name in ('', '.', '..') or '\\' in str(relative):
            raise ValueError('Unsafe calibration resource path')
        path = calibration / relative.name
        if path.is_symlink() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Original calibration identity differs')
        assets.append((path, row))
    files = []
    # Copy software only, including its unchanged converter/tests. A private
    # adjacent assets directory makes original DEFAULT_STATS resolve correctly.
    for path in sorted(source.rglob('*')):
        rel = path.relative_to(source)
        if '.git' in rel.parts or '__pycache__' in rel.parts or path.suffix == '.pyc' or rel.parts[0] == 'third_party':
            continue
        if path.is_symlink():
            raise ValueError('Unexpected source symlink: '+str(path))
        if path.is_file():
            files.append((path, rel, sha(path)))
    root = output / 'Psi0'
    root.mkdir(parents=True)
    records = []
    for path, rel, digest in files:
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        if sha(target) != digest:
            raise ValueError('Private software copy differs: '+str(rel))
        records.append(dict(path=rel.as_posix(), source_sha256=digest))
    for path, row in assets:
        target = root / 'real/SONIC/assets' / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and sha(target) != row['sha256']:
            raise ValueError('Existing source calibration differs from restored calibration')
        shutil.copyfile(path, target)
    for name, path in resources.items():
        target = root / 'third_party' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(path, target_is_directory=True)
    report = dict(schema='humanoiddojo-real-private-software-v1',
                  source=str(source), prepared_root=str(root),
                  software_files=records, calibration=provenance,
                  external_source_aliases={k:str(v) for k,v in resources.items()},
                  original_source_modified=False, hardware_connected=False,
                  software_started=False,
                  scope='Source/resource preparation only; startup and offline data checks must be executed separately.')
    (output / 'preparation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--sonic-source', type=Path)
    parser.add_argument('--simple-source', type=Path)
    args = parser.parse_args()
    try:
        report = prepare(args.output, args.source, args.sonic_source, args.simple_source)
    except (ValueError, OSError, KeyError) as error:
        parser.exit(2, str(error)+'\n')
    print(json.dumps(dict(prepared_root=report['prepared_root'],
                          files=len(report['software_files']), hardware_connected=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
