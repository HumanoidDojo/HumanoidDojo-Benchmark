"""Copy only the active NVIDIA driver ABI into a new, verifiable bundle."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--library-directory', type=Path, required=True)
    p.add_argument('--nvidia-smi', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    source = a.library_directory.resolve(strict=True)
    binary = a.nvidia_smi.resolve(strict=True)
    out = a.output.resolve()
    if out.exists() or out.is_relative_to(source) or source.is_relative_to(out):
        p.error('Output must be new and separate from source libraries')
    versions = set(subprocess.check_output(
        [str(binary), '--query-gpu=driver_version', '--format=csv,noheader'], text=True).splitlines())
    if len(versions) != 1:
        raise ValueError('Expected one active driver version')
    version = versions.pop()
    (out/'lib').mkdir(parents=True)
    (out/'bin').mkdir()
    files = {}
    candidates = [(x, 'lib/'+x.name) for x in sorted(source.iterdir())
                  if x.name.startswith(('libcuda.so', 'libnvidia-')) and x.is_file()
                  and x.resolve().name.endswith('.'+version)]
    candidates.append((binary, 'bin/nvidia-smi'))
    for src, relative in candidates:
        target = out/relative
        shutil.copy2(src.resolve(), target)
        h = hashlib.sha256()
        with target.open('rb') as f:
            for block in iter(lambda: f.read(8 << 20), b''):
                h.update(block)
        files[relative] = dict(bytes=target.stat().st_size, sha256=h.hexdigest(), source=str(src.resolve()))
    if not {'lib/libcuda.so.1', 'lib/libnvidia-ml.so.1'} <= files.keys():
        raise ValueError('Explicit directory lacks the active driver ABI; incomplete bundle retained')
    (out/'manifest.json').write_text(json.dumps(dict(schema='humanoiddojo-driver-bundle-v1',
        driver_version=version, files=files,
        scope='hardware driver ABI only; no host Python/CUDA toolkit or model environment'), indent=2)+'\n')
    print(json.dumps(dict(files=len(files), bytes=sum(x['bytes'] for x in files.values()), driver=version)))


if __name__ == '__main__':
    main()
