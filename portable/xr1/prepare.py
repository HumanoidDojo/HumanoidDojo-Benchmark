"""Materialize a hash-checked XR-1 overlay without changing the archived source."""
import hashlib
import json
from pathlib import Path
import shutil


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def snapshot(root):
    root = Path(root)
    result = []
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('Symlink inputs are not accepted: ' + str(path))
        if path.is_file():
            result.append(dict(path=path.relative_to(root).as_posix(), bytes=path.stat().st_size, sha256=sha(path)))
    return result


def replace_exact(path, old, new):
    text = path.read_text()
    if text.count(old) != 1:
        raise ValueError('Frozen patch context differs: ' + str(path))
    path.write_text(text.replace(old, new))


def prepare(repo, output):
    repo, output = Path(repo).resolve(strict=True), Path(output).resolve()
    if (output.is_relative_to(repo) and not output.is_relative_to(repo / 'runs')) or repo.is_relative_to(output):
        raise ValueError('Source and output must be disjoint')
    if output.exists():
        raise FileExistsError('A new overlay directory is required')
    rows = json.loads((repo / 'policies/XR1/source-files.json').read_text())
    for row in rows:
        relative = Path(row['path'])
        path = repo / relative
        if relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(repo):
            raise ValueError('Source manifest escapes the repository')
        if path.is_symlink() or path.stat().st_size != row['bytes'] or sha(path) != row['sha256']:
            raise ValueError('Frozen source mismatch: ' + row['path'])
    original = repo / 'benchmark/sources/models/XR-1'
    if any(p.is_symlink() for p in (original / 'source').rglob('*')):
        raise ValueError('Source tree contains a symlink')
    # Refuse extra source files: sys.path must not expose unreviewed injected modules.
    expected = {r['path'] for r in rows if r['path'].startswith('benchmark/sources/models/XR-1/source/')}
    actual = {p.relative_to(repo).as_posix() for p in (original / 'source').rglob('*') if p.is_file()}
    if actual != expected:
        raise ValueError('Archived source file set differs')
    shutil.copytree(original / 'source', output / 'source')
    supplement = repo / 'portable/xr1/source-supplement'
    supplement_rows = json.loads((repo/'portable/xr1/source-supplement.json').read_text())['files']
    if snapshot(supplement) != sorted(supplement_rows, key=lambda row: row['path']):
        raise ValueError('Supplementary upstream source identity differs')
    upstream = json.loads((original/'source_provenance.json').read_text())['source_file_sha256']
    for row in supplement_rows:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts or upstream.get(row['path']) != row['sha256']:
            raise ValueError('Supplement is not bound to the archived upstream source')
        destination = output/'source'/relative
        if destination.exists():
            raise ValueError('Supplement must not override archived source')
        destination.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(supplement/relative,destination)
    for name in ('h01_data.py', 'h01_training.py'):
        shutil.copyfile(original / name, output / name)
    patches = []
    relative = 'source/lerobot/common/policies/xr1/configuration_xr1_stage2.py'
    replace_exact(output / relative, '    tokenizer_max_length: int = 48',
                  '    tokenizer_path: str | None = None\n    tokenizer_max_length: int = 48')
    patches.append(relative)
    relative = 'source/lerobot/common/policies/xr1/modeling_xr1_stage2.py'
    replace_exact(output / relative, '''        if self.config.real_robot_dev:
            self.language_tokenizer = AutoTokenizer.from_pretrained(f"{REAL_ROBOT_DEPLOY_ROOT_PATH}/PretrainModel/paligemma-3b-pt-224")
        else:
            self.language_tokenizer = AutoTokenizer.from_pretrained("../pretrained/paligemma-3b-pt-224")''',
                  '''        if not config.tokenizer_path or not Path(config.tokenizer_path).is_absolute():
            raise ValueError("Explicit absolute tokenizer_path is required")
        self.language_tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_path, local_files_only=True)''')
    patches.append(relative)
    replace_exact(output / 'h01_training.py', '        stage1_supervised=False,',
                  '        stage1_supervised=False,\n        tokenizer_path=str(TOKENIZER),')
    patches.append('h01_training.py')
    write(output / 'overlay.json', dict(schema='humanoiddojo-xr1-overlay-v1',
          source_manifest_sha256=sha(repo / 'policies/XR1/source-files.json'),
          source_supplement_manifest_sha256=sha(repo/'portable/xr1/source-supplement.json'),
          patches=patches, files=snapshot(output)))
    return output
