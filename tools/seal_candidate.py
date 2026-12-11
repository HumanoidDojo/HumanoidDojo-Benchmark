"""Seal an explicit local candidate. Never commits, uploads, tags or publishes."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tarfile


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate-id', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if json.loads((root / 'resources/publication-scope.json').read_text())['project'] != 'HumanoidDojo':
        raise ValueError('Unexpected candidate identity')
    out = args.output.resolve()
    if not args.output.is_absolute() or out.exists() or out.is_relative_to(root) or root.is_relative_to(out):
        raise ValueError('Output must be a new absolute directory disjoint from the candidate')
    rows = []
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if relative.parts[0] in {'.git', 'envs', 'data', 'models', 'runs', 'videos', 'downloads', 'reports'} or '__pycache__' in relative.parts or path.suffix == '.pyc':
            continue
        if path.is_symlink():
            raise ValueError('Candidate contains a symlink: ' + str(relative))
        if not path.is_file() or str(relative) == 'release/FILES.json':
            continue
        if path.suffix.lower() in {'.pt', '.pth', '.onnx', '.safetensors', '.ckpt', '.bin'}:
            raise ValueError('Weight-shaped payload requires review: ' + str(relative))
        rows.append({'path': relative.as_posix(), 'bytes': path.stat().st_size, 'sha256': digest(path)})
    manifest = {'candidate_id': args.candidate_id, 'scope': 'local technical review candidate; not a publication decision',
                'files': rows, 'file_count': len(rows), 'bytes': sum(x['bytes'] for x in rows)}
    manifest_path = root / 'release/FILES.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    out.mkdir(parents=True)
    archive = out / 'HumanoidDojo-candidate.tar.gz'
    members = rows + [{'path': 'release/FILES.json', 'bytes': manifest_path.stat().st_size,
                       'sha256': digest(manifest_path)}]
    with archive.open('xb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=1, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode='w|') as tar:
            for row in sorted(members, key=lambda x: x['path']):
                path = root / row['path']
                info = tar.gettarinfo(str(path), arcname='HumanoidDojo/' + row['path'])
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ''
                with path.open('rb') as stream:
                    tar.addfile(info, stream)
    expected = {'HumanoidDojo/' + x['path']: x for x in members}
    seen = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            if not member.isfile() or member.name not in expected or member.name in seen:
                raise ValueError('Unexpected archive member')
            row = expected[member.name]
            h = hashlib.sha256()
            with tar.extractfile(member) as stream:
                for block in iter(lambda: stream.read(8 << 20), b''):
                    h.update(block)
            if member.size != row['bytes'] or h.hexdigest() != row['sha256']:
                raise ValueError('Archive member differs from manifest: ' + member.name)
            seen.add(member.name)
    if seen != set(expected):
        raise ValueError('Archive member set differs')
    for row in members:
        if digest(root / row['path']) != row['sha256']:
            raise ValueError('Candidate changed during sealing')
    receipt = {'status': 'passed', 'candidate_id': args.candidate_id,
               'archive_filename': archive.name, 'archive_bytes': archive.stat().st_size,
               'archive_sha256': digest(archive), 'files': len(members),
               'manifest_sha256': digest(manifest_path), 'published': False}
    (out / 'PACKAGE.json').write_text(json.dumps(receipt, indent=2) + '\n')
    (out / (archive.name + '.sha256')).write_text(receipt['archive_sha256'] + '  ' + archive.name + '\n')
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
