"""Compile the unchanged snapshot reader against this Conda environment's MuJoCo."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

PACKAGE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path, help='New native-library directory outside scoring sources')
    parser.add_argument('--compiler', default='g++')
    args = parser.parse_args()
    import mujoco
    if mujoco.__version__ != '3.3.1':
        parser.error('Install mujoco==3.3.1 in the selected Conda environment before building')
    source = PACKAGE / 'native/physics_snapshot.cc'
    original = json.loads((PACKAGE / 'native/build.json').read_text())
    if digest(source) != original['source_sha256']:
        parser.error('Native snapshot source differs from its original ABI lock')
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink() or output.resolve().is_relative_to(PACKAGE):
        parser.error('--output must be a new directory outside the scoring sources')
    compiler = shutil.which(args.compiler)
    if compiler is None:
        parser.error('C++ compiler is missing: ' + args.compiler)
    include = Path(mujoco.__file__).parent / 'include'
    library = Path(mujoco.__file__).parent / 'libmujoco.so.3.3.1'
    if not (include / 'mujoco/mujoco.h').is_file() or not library.is_file():
        parser.error('MuJoCo wheel must contain the 3.3.1 headers and native library')
    output.mkdir(parents=True)
    target = output / 'libphysics_snapshot.so'
    command = [compiler, '-std=c++17', '-O3', '-fPIC', '-shared', '-static-libstdc++', '-static-libgcc',
               str(source), '-I' + str(include), '-L' + str(library.parent), '-l:libmujoco.so.3.3.1',
               '-o', str(target)]
    try:
        subprocess.run(command, check=True)
    except BaseException:
        target.unlink(missing_ok=True)
        output.rmdir()
        raise
    receipt = dict(schema='humanoiddojo-native-scoring-build-v1', source_sha256=digest(source),
                   binary_sha256=digest(target), mujoco_version=mujoco.__version__, command=command,
                   compiler=subprocess.check_output([compiler, '--version'], text=True).splitlines()[0])
    target.with_suffix('.build.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(dict(library=str(target), receipt=str(target.with_suffix('.build.json'))), indent=2))


if __name__ == '__main__':
    main()
