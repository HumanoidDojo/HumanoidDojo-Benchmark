"""Verify a weight-free delivery and assemble an explicit private runtime copy.

Only standard library modules are used. No network, cache search or implicit
dependency lookup is performed. Neither input directory is modified.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path, PurePosixPath


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def checked_path(root, name):
    rel = PurePosixPath(name)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError('Unsafe manifest path: ' + name)
    path = root.joinpath(*rel.parts)
    if any(p.is_symlink() for p in [path, *path.parents] if p != root.parent):
        raise ValueError('Symlink input is not supported: ' + name)
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError('Input escapes explicit root')
    return path


def check_file(root, row):
    path = checked_path(root, row['path'])
    if not path.is_file():
        raise ValueError('Missing explicitly supplied file: ' + row['path'])
    if path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
        raise ValueError('File identity mismatch: ' + row['path'])
    return path


def verify_delivery(delivery):
    spec = json.loads((delivery / 'DELIVERY.json').read_text())
    bundle = delivery / 'bundle'
    rows = spec['included_files']
    names = [r['path'] for r in rows]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate file records')
    actual = {str(p.relative_to(bundle)) for p in bundle.rglob('*') if p.is_file()}
    if actual != set(names):
        raise ValueError('Delivery file set differs from manifest')
    for row in rows:
        check_file(bundle, row)
    manifest = check_file(bundle, spec['original_manifest_file'])
    original = json.loads(manifest.read_text())
    expected = {x['path']: x for x in original}
    expected[spec['original_manifest_file']['path']] = spec['original_manifest_file']
    combined = rows + spec['external_dependencies']
    if len(combined) != len(expected) or {x['path']: x for x in combined} != expected:
        raise ValueError('Included and external files do not reconstruct original manifest')
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['verify', 'prepare'])
    parser.add_argument('--delivery', required=True, type=Path)
    parser.add_argument('--dependencies', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    delivery = args.delivery.resolve()
    spec = verify_delivery(delivery)
    if args.mode == 'verify':
        print(json.dumps({'status': 'passed', 'scope': 'weight-free file integrity',
                          'files': len(spec['included_files']),
                          'external_dependency_files': len(spec['external_dependencies'])}))
        return
    if args.dependencies is None or args.output is None:
        parser.error('prepare requires --dependencies and --output')
    deps, out = args.dependencies.resolve(), args.output.resolve()
    if out.exists():
        raise ValueError('Output must be new')
    if any(out.is_relative_to(x) or x.is_relative_to(out) for x in [delivery, deps]):
        raise ValueError('Output and input roots must be disjoint')
    # Validate every external dependency before creating an output directory.
    for row in spec['external_dependencies']:
        check_file(deps, row)
    out.mkdir(parents=True)
    for root, rows in [(delivery / 'bundle', spec['included_files']),
                       (deps, spec['external_dependencies'])]:
        for row in rows:
            source = check_file(root, row)
            target = out / row['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            check_file(out, row)
    print(json.dumps({'status': 'passed', 'scope': 'private assembled runtime; do not publish',
                      'original_manifest_sha256': spec['original_manifest_file']['sha256'],
                      'files': len(spec['included_files']) + len(spec['external_dependencies'])}))


if __name__ == '__main__':
    main()
