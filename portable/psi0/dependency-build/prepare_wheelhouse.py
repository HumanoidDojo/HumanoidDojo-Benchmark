"""Prepare the separate derived GPU wheelhouse; preflight all local wheels before network use."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
import shutil
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
helpers = runpy.run_path(str(HERE / 'dependencies.py'))
sha, explicit, new_output = (helpers[n] for n in ['sha', 'explicit', 'new_output'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--built-wheels', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if not sys.flags.isolated or not sys.dont_write_bytecode:
        raise ValueError('Run with python3 -I -B')
    built = explicit(args.built_wheels)
    output = new_output(args.output, [HERE, built])
    rows = json.loads((HERE / 'gpu-derived-wheels-manifest.json').read_text())
    origin_rows = json.loads((HERE / 'gpu-derived-origins.json').read_text())
    origins = {r['file']: r for r in origin_rows}
    if len(origins) != len(origin_rows) or len({r['file'] for r in rows}) != len(rows) or set(origins) != {r['file'] for r in rows}:
        raise ValueError('Nonunique or inconsistent wheel manifest')
    expected_lock = ''.join(f"{r['name']}=={r['version']} --hash=sha256:{r['sha256']}\n" for r in rows)
    if (HERE / 'gpu-derived-requirements.lock').read_text() != expected_lock:
        raise ValueError('Derived requirements lock differs')
    missing = []
    for row in rows:
        name = row['file']; origin = origins[name]
        if Path(name).name != name or bool(origin.get('url')) == bool(origin.get('built_wheel')):
            raise ValueError('Invalid wheel origin')
        if 'built_wheel' in origin:
            p = built / name
            if not p.exists():
                missing.append(name)
            elif explicit(str(p)).stat().st_size != row['bytes'] or sha(p) != row['sha256']:
                raise ValueError('Built wheel differs from derived lock: ' + name)
        elif not origin['url'].startswith('https://'):
            raise ValueError('Expected HTTPS source')
    free = shutil.disk_usage(output.parent).free
    required = (sum(r['bytes'] for r in rows) * 11 + 9) // 10
    report = {'wheel_count': len(rows), 'missing_built_wheels': missing,
              'free_bytes': free, 'minimum_bytes': required, 'network_attempted': False,
              'status': 'ready_for_download' if not missing and free >= required else 'blocked_before_download'}
    print(json.dumps(report, indent=2))
    if missing or free < required:
        return 2
    if args.check_only:
        return 0
    output.mkdir(); (output / 'wheels').mkdir()

    def acquire(row):
        name = row['file']; origin = origins[name]
        part = output / 'wheels' / (name + '.part')
        stream = (built / name).open('rb') if 'built_wheel' in origin else urllib.request.urlopen(origin['url'], timeout=45)
        size = 0
        with stream, part.open('xb') as f:
            while True:
                data = stream.read(1048576)
                if not data:
                    break
                size += len(data)
                if size > row['bytes']:
                    raise ValueError('Unexpected oversized wheel: ' + name)
                f.write(data)
        if size != row['bytes'] or sha(part) != row['sha256']:
            raise ValueError('Wheel identity mismatch: ' + name)
        part.rename(output / 'wheels' / name)

    with ThreadPoolExecutor(max_workers=3) as executor:
        list(executor.map(acquire, rows))
    for source, target in [('gpu-derived-wheels-manifest.json', 'wheels-manifest.json'),
                           ('gpu-derived-requirements.lock', 'requirements.lock')]:
        shutil.copyfile(HERE / source, output / target)
    (output / 'download-receipt.json').write_text(json.dumps({'status': 'all_file_identities_verified',
        'runtime_accepted': False, 'manifest_sha256': sha(HERE / 'gpu-derived-wheels-manifest.json')}, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
