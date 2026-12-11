"""Install the original native-v4 FFmpeg6 package builds in an isolated Conda prefix."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT/'environments/conda/native-video/runtime-lock.json'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def conda_archive_url(path):
    # Conda 24 treats an encoded epoch separator (%21) as part of the
    # filename when matching extracted package-cache records. Keep the safe
    # URL character '!' literal while retaining escaping for path spaces.
    return Path(path).absolute().as_uri().replace('%21', '!')


def package_filename(row):
    url = urlsplit(row['url'])
    parts = Path(unquote(url.path)).parts
    if (url.scheme != 'https' or url.hostname != 'conda.anaconda.org'
            or url.username or url.password or url.query or url.fragment
            or '..' in parts or len(parts) < 4 or parts[1] != 'conda-forge'
            or parts[2] not in ('linux-64', 'noarch')):
        raise ValueError('Unexpected fixed Conda package URL')
    if len(row['sha256']) != 64 or len(row['md5']) != 32:
        raise ValueError('Both SHA256 and Conda archive identity are required')
    return parts[-1]


def download(row, cache, offline):
    target = cache/package_filename(row)
    if target.is_file() and digest(target) == row['sha256']:
        return target
    if target.exists():
        raise ValueError('Cached package differs; preserve it and select a new --cache: '+target.name)
    if offline:
        raise ValueError('Offline package missing: '+target.name)
    temporary = target.with_suffix(target.suffix+'.partial')
    with urlopen(Request(row['url'], headers={'User-Agent': 'HumanoidDojo-Conda-runtime/1'}), timeout=120) as source, temporary.open('wb') as output:
        total = 0
        while block := source.read(8 << 20):
            total += len(block)
            if row.get('size') and total > row['size']:
                raise ValueError('Package exceeds its original archive size: '+target.name)
            output.write(block)
    if ((row.get('size') and total != row['size']) or digest(temporary) != row['sha256']):
        raise ValueError('Downloaded package differs from the original fixed build: '+target.name)
    temporary.replace(target)
    return target


def verify(prefix, lock):
    records = {d['name']: d for p in (prefix/'conda-meta').glob('*.json')
               for d in [json.loads(p.read_text())]}
    bad = [row['name'] for row in lock['packages']
           if row['name'] not in records or any(records[row['name']].get(k) != row[k] for k in ('version', 'build'))]
    if bad:
        raise ValueError('Installed Conda package builds differ: '+repr(bad))
    files = []
    for row in lock['original_runtime_files']:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Invalid original runtime path')
        path = prefix/relative
        if not path.is_file() or not path.resolve().is_relative_to(prefix.resolve()):
            raise ValueError('Missing or external runtime library: '+relative.as_posix())
        sha = digest(path)
        files.append(dict(path=relative.as_posix(), bytes=path.stat().st_size,
                          sha256=sha, original_sha256=row['sha256'],
                          original_bytes_equal=sha == row['sha256']))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', LD_LIBRARY_PATH=str(prefix/'lib'))
    env.pop('LD_PRELOAD', None)
    result = subprocess.run([str(prefix/'bin/ffmpeg'), '-version'], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True)
    if not result.stdout.startswith('ffmpeg version 6.0 '):
        raise ValueError('The installed FFmpeg binary is not the original major/minor version')
    return dict(passed=True, packages_verified=len(lock['packages']),
                original_runtime_files_present=len(files), files=files,
                original_file_bytes_equal=all(row['original_bytes_equal'] for row in files),
                ffmpeg_version=result.stdout.splitlines()[0],
                prefix_relocation='Conda relocates its own files to this new prefix; raw identities and numerical decode checks are recorded separately',
                gpu_used=False, model_loaded=False, training_started=False,
                neural_or_video_decode_acceptance=False)


def install(args):
    project = args.project.expanduser().absolute()
    prefix = project/'envs/native-video'
    cache = (args.cache or project/'runs/.cache/native-video').expanduser().absolute()
    lock = json.loads(LOCK.read_text())
    for row in lock['packages']:
        package_filename(row)
    marker = prefix.parent/'.native-video-setup.json'
    identity = dict(schema='humanoiddojo-owned-native-video-v1', prefix=str(prefix), lock_sha256=digest(LOCK))
    if args.dry_run:
        print(json.dumps(dict(prefix=str(prefix), cache=str(cache), packages=len(lock['packages']),
                              download_bytes=sum(row.get('size') or 0 for row in lock['packages']),
                              gpu_used=False, docker_used=False, training_started=False), indent=2))
        return
    if shutil.which(args.conda) is None:
        raise ValueError('Conda is required; use --conda /absolute/path/to/conda')
    if prefix.exists() or marker.exists():
        if not args.resume or not marker.is_file() or marker.is_symlink():
            raise ValueError('Environment already exists; --resume only accepts this installer\'s own prefix')
        previous = json.loads(marker.read_text())
        if any(previous.get(k) != v for k, v in identity.items()):
            raise ValueError('Owned prefix identity or original lock differs; use another --project')
        if prefix.exists() and not (prefix/'conda-meta/history').is_file():
            raise ValueError('Conda creation was interrupted; preserve that prefix and select a new --project')
    prefix.parent.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(dict(identity, status='installing'), indent=2)+'\n')
    try:
        archives = [download(row, cache, args.offline) for row in lock['packages']]
        explicit = cache/'explicit-linux-64.txt'
        explicit.write_text('@EXPLICIT\n'+''.join(conda_archive_url(path)+'#'+row['md5']+'\n' for path, row in zip(archives, lock['packages'])))
        if not prefix.exists():
            env = dict(os.environ, CONDA_PKGS_DIRS=str(cache/'conda-pkgs'), CUDA_VISIBLE_DEVICES='')
            subprocess.run([args.conda, 'create', '-y', '--offline', '--copy', '--no-default-packages',
                            '--prefix', str(prefix), '--file', str(explicit)], env=env, check=True)
        report = dict(verify(prefix, lock), runtime=str(prefix), lock_sha256=identity['lock_sha256'],
                      fixed_package_archive_sha256_verified=True)
        (prefix/'dojo-runtime-verification.json').write_text(json.dumps(report, indent=2)+'\n')
        marker.write_text(json.dumps(dict(identity, status='complete'), indent=2)+'\n')
        print(json.dumps(dict(installed=True, runtime=str(prefix), resource_argument='runtime='+str(prefix),
                              report=str(prefix/'dojo-runtime-verification.json')), indent=2))
    except Exception as error:
        marker.write_text(json.dumps(dict(identity, status='failed', error_type=type(error).__name__), indent=2)+'\n')
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=ROOT)
    parser.add_argument('--conda', default='conda')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--offline', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    install(parser.parse_args())


if __name__ == '__main__':
    main()
