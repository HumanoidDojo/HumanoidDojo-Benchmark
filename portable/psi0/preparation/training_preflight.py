"""Read-only Psi0 resource checks. This never downloads, installs or starts training."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
import shutil
import sys


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def root(value):
    p = Path(value)
    if not p.is_absolute() or not p.is_dir():
        raise ValueError('Expected an explicit absolute directory: ' + str(p))
    return p.resolve(strict=True)


def file_at(base, name):
    rel = Path(name)
    if rel.is_absolute() or '..' in rel.parts or not rel.parts:
        raise ValueError('Unsafe relative path: ' + name)
    p = base
    for part in rel.parts:
        p = p / part
        if p.is_symlink():
            raise ValueError('Symlink is not an isolated resource: ' + name)
    if not p.is_file() or not p.resolve().is_relative_to(base):
        raise ValueError('Missing resource: ' + name)
    return p


def read(base, name):
    return json.loads(file_at(base, name).read_text())


def verify(base, records, key='path'):
    seen = set()
    for row in records:
        name = row[key]
        if name in seen:
            raise ValueError('Duplicate resource: ' + name)
        seen.add(name)
        p = file_at(base, name)
        if 'bytes' in row and p.stat().st_size != row['bytes']:
            raise ValueError('Size mismatch: ' + name)
        if sha(p) != row['sha256']:
            raise ValueError('SHA256 mismatch: ' + name)
    return {'verified_files': len(seen), 'scope': 'file identity only; not runtime acceptance'}


def dependencies(repo, built_wheels=None, storage=None):
    gpu = repo / 'portable/psi0/gpu'
    rows = read(gpu, 'wheels-manifest.json')
    origins = read(gpu, 'wheel-origins.json')
    by_name = {r['file']: r for r in rows}
    by_origin = {r['file']: r for r in origins}
    if len(by_name) != len(rows) or len(by_origin) != len(origins) or by_name.keys() != by_origin.keys():
        raise ValueError('Wheel/origin lists must be unique and match exactly')
    lock = ''.join(f"{r['name']}=={r['version']} --hash=sha256:{r['sha256']}\n" for r in rows)
    if file_at(gpu, 'requirements.lock').read_text() != lock:
        raise ValueError('Requirements lock differs from wheel manifest')
    missing = []
    for name, origin in by_origin.items():
        if Path(name).name != name or name in {'.', '..'}:
            raise ValueError('Wheel name must be a filename')
        if bool(origin.get('url')) == bool(origin.get('vendor') or origin.get('built_wheel')):
            raise ValueError('Expected exactly one wheel origin: ' + name)
        if origin.get('url'):
            if not origin['url'].startswith('https://'):
                raise ValueError('Expected HTTPS origin')
            continue
        # A source archive does not replace the locked binary wheel.
        location = root(built_wheels) if built_wheels else gpu
        relative = name if built_wheels else origin.get('vendor', 'vendor/' + name)
        if not (location / relative).exists():
            missing.append(name)
        else:
            verify(location, [{**by_name[name], 'path': relative}])
    total = sum(r['bytes'] for r in rows)
    result = {'wheel_count': len(rows), 'wheel_bytes': total,
              'direct_url_count': sum(bool(r.get('url')) for r in origins),
              'missing_locked_built_wheels': missing,
              'network_attempted': False, 'download_started': False,
              'download_preflight_passed': not missing}
    if storage:
        free = shutil.disk_usage(root(storage)).free
        required = (total * 11 + 9) // 10
        result['storage'] = {'available_bytes': free, 'minimum_download_bytes': required,
                             'includes_image_weights_training_output': False}
        result['download_preflight_passed'] &= free >= required
    else:
        result['storage'] = 'not_checked'
        result['download_preflight_passed'] = False
    return result


def view_check(repo, view, steps):
    # Reuse the candidate's data contract checker, not its training launcher.
    # Bind executable checker and its configuration to this supplement's lock.
    tool_root = Path(__file__).resolve().parent
    bindings = read(tool_root, 'candidate-bindings.json')
    verify(repo, bindings)
    module = runpy.run_path(str(file_at(repo, 'portable/psi0/train_entry.py')))
    data = root(view)
    receipt = read(data, 'meta/conversion.json')
    for name in receipt['view_files']:
        file_at(data, name)
    result = module['inspect_view'](data)
    ids = result['source_episode_ids']
    if result['episodes'] != len(ids) or len(set(ids)) != len(ids) or result['frames'] <= 0:
        raise ValueError('Inconsistent episode/frame metadata')
    if steps == 40000 and (result['episodes'] != 50 or set(ids) != set(range(50))):
        raise ValueError('Formal recipe requires all 50 episodes (0..49); sample-only input rejected')
    result['usage'] = 'formal_input_identity' if steps == 40000 else 'smoke_input_identity'
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', required=True)
    p.add_argument('--download-preflight', action='store_true')
    p.add_argument('--built-wheels')
    p.add_argument('--storage', help='Existing absolute target directory; never created or written')
    p.add_argument('--view')
    p.add_argument('--steps', type=int, choices=[50, 40000], default=50)
    p.add_argument('--sources', help='Explicit bundle root containing benchmark/sources/...')
    p.add_argument('--wheelhouse')
    p.add_argument('--foundation')
    p.add_argument('--clip')
    a = p.parse_args(argv)
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError('Run with python3 -I -B')
    repo = root(a.repo)
    report = {'scope': 'read-only file identity and acquisition preflight',
              'launch_ready': False, 'training_started': False,
              'dependencies': dependencies(repo, a.built_wheels, a.storage)}
    if a.download_preflight:
        ok = report['dependencies']['download_preflight_passed']
        report['status'] = 'download_inputs_checked_not_downloaded' if ok else 'blocked_before_download'
        return report, 0 if ok else 2
    missing = []
    if a.view:
        report['view'] = view_check(repo, a.view, a.steps)
    else:
        missing.append('view')
    for label, rows, key in [
        ('sources', read(repo, 'portable/psi0/source-lock.json'), 'path'),
        ('wheelhouse', read(repo, 'portable/psi0/gpu/wheels-manifest.json'), 'file')]:
        value = getattr(a, label)
        if value:
            report[label] = verify(root(value), rows, key)
            if label == 'wheelhouse' and {f.name for f in root(value).iterdir()} != {r['file'] for r in rows}:
                raise ValueError('Unlisted files in wheelhouse')
        else:
            missing.append(label)
    for group in read(repo, 'portable/psi0/weights/manifest.json')['groups']:
        value = getattr(a, group['id'])
        if value:
            report[group['id']] = verify(root(value), group['files'])
        else:
            missing.append(group['id'])
    report['missing_explicit_inputs'] = missing
    report['remaining_runtime_checks'] = ['isolated image build', 'configuration import',
                                         'real data loading', 'training/save/reload']
    report['status'] = 'incomplete_inputs' if missing else 'input_files_checked_runtime_not_accepted'
    return report, 2 if missing else 0


if __name__ == '__main__':
    try:
        result, code = main()
    except (ValueError, OSError, KeyError, TypeError) as error:
        result, code = {'status': 'invalid_input', 'launch_ready': False, 'error': str(error)}, 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(code)
