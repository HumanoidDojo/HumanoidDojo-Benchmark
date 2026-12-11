"""Verify retained runtime bytes after installation, without loading a model."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import sysconfig


def verify(runtime, lock_file):
    lock = json.loads(Path(lock_file).read_text())
    manifest_file = Path(runtime)/'manifest.json'
    if hashlib.sha256(manifest_file.read_bytes()).hexdigest() != lock['manifest_sha256']:
        raise ValueError('Runtime manifest differs from the source lock')
    if (sys.version_info.major, sys.version_info.minor) != (3, 11):
        raise ValueError('The retained native ONNX Runtime build requires CPython 3.11')
    if platform.system() != 'Linux' or platform.machine() != 'x86_64':
        raise ValueError('The retained runtime is Linux x86_64 only')
    manifest = json.loads(manifest_file.read_text())
    site = Path(sysconfig.get_path('purelib'))
    count = 0
    for package in manifest['packages']:
        if importlib.metadata.version(package['name']) != package['version']:
            raise ValueError('Installed version differs: '+package['name'])
        for row in package['payload']:
            path = site/row['path']
            if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('Installed runtime bytes differ: '+row['path'])
            count += 1
    import onnxruntime
    import mujoco
    import numpy
    if onnxruntime.__version__ != lock['onnxruntime_version'] or onnxruntime.get_build_info() != lock['onnxruntime_build_info']:
        raise ValueError('Original ONNX Runtime version/build identity differs')
    return dict(status='verified', payload_files=count, payload_bytes_unchanged=True,
                project_derived_distribution=True, upstream_wheels=False,
                python=sys.version, onnxruntime=onnxruntime.__version__,
                onnxruntime_build=onnxruntime.get_build_info(), mujoco=mujoco.__version__,
                numpy=numpy.__version__, closed_loop_acceptance=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runtime', type=Path, required=True)
    parser.add_argument('--lock', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.runtime, args.lock), indent=2))


if __name__ == '__main__':
    main()
