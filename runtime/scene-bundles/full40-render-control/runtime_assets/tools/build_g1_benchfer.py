#!/usr/bin/env python3
"""Audit/build a byte-preserving four-scene offline-render transfer package.

No datasets, environments or logs are copied. Default operation only audits;
--build explicitly publishes a new package into an empty output directory.
Run with CPU Python containing usd-core (no SimulationApp is initialized).
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import xml.etree.ElementTree as ET

SCENES = ('office', 'retail', 'factory', 'reference_apartment')
PROFILES = ('original', 'midday', 'evening')
HERE = Path(__file__).resolve().parent
TEMPLATES = ('README.txt', 'setup.sh', 'render.sh', 'verify.py', 'hardware_check.py',
             'requirements-cpu.txt', 'requirements-isaac.txt',
             'requirements-isaac-extra.txt')
FORBIDDEN = {'.git', '__pycache__', '.pytest_cache', '.mypy_cache',
             '.ruff_cache', '.cache', 'uv_cache', 'datasets', 'logs',
             'node_modules', '.venv', '.isaac-venv', '.blender-venv'}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                     allow_nan=False) + '\n')


class Closure:
    def __init__(self, roots):
        self.roots = sorted(roots, key=lambda row: len(str(row[0])), reverse=True)
        self.files = {}
        self.reasons = defaultdict(set)
        self.xml_seen = set()
        self.usd_report = []

    def add(self, path, reason):
        path = Path(path).resolve(strict=True)
        if not path.is_file():
            raise ValueError(f'Expected regular file: {path}')
        for source, target in self.roots:
            if path.is_relative_to(source):
                relative = Path(target) / path.relative_to(source)
                break
        else:
            raise ValueError(f'Asset outside explicit source roots: {path}')
        # Selection is an allowlist. Fail on unexpected credentials/caches,
        # rather than quietly adding a new directory to a redistributable pack.
        if (set(relative.parts) & FORBIDDEN or path.name.startswith('.env')
                or path.suffix.lower() in {'.pem', '.key', '.p12', '.pfx', '.pyc'}
                or path.name in {'id_rsa', 'id_ed25519', 'credentials.json', 'token.json'}):
            raise ValueError(f'Forbidden package entry: {path}')
        name = relative.as_posix()
        previous = self.files.get(name)
        if previous is not None and previous != path:
            raise ValueError(f'Target collision: {name}')
        self.files[name] = path
        self.reasons[name].add(reason)

    def tree(self, folder, reason, pattern='*'):
        folder = Path(folder)
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        for path in sorted(folder.rglob(pattern)):
            relative = path.relative_to(folder)
            if set(relative.parts) & FORBIDDEN or any(p.startswith('.venv') for p in relative.parts):
                continue
            if path.is_file() and path.suffix != '.pyc':
                self.add(path, reason)

    def xml(self, path):
        path = Path(path).resolve(strict=True)
        if path in self.xml_seen:
            return
        self.xml_seen.add(path)
        self.add(path, 'MJCF')
        root = ET.parse(path).getroot()
        compiler = root.find('compiler')
        for node in root.findall('include'):
            self.xml(path.parent / node.attrib['file'])
        for node in root.findall('asset/*'):
            if not node.get('file'):
                continue
            directory = ''
            if compiler is not None:
                key = 'meshdir' if node.tag in {'mesh', 'skin'} else 'texturedir'
                directory = compiler.get(key, compiler.get('assetdir', ''))
            self.add(path.parent / directory / node.get('file'), 'MJCF asset')

    def usd(self, path, scene):
        try:
            from pxr import UsdUtils
        except ImportError as exc:
            raise RuntimeError('Builder requires CPU usd-core; no Isaac/GPU initialization is needed') from exc
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(path))
        if unresolved:
            raise ValueError(f'Unresolved USD dependencies in {path}: {list(unresolved)}')
        for layer in layers:
            self.add(layer.realPath, 'USD layer')
        for asset in assets:
            if '://' in asset:
                raise ValueError(f'Remote USD dependency cannot be bundled: {asset}')
            self.add(asset, 'USD asset')
        self.usd_report.append(dict(scene=scene, layers=len(layers), assets=len(assets), unresolved=[]))


def collect(args):
    tools = args.tools_root.resolve(strict=True)
    hb = args.humanoidbench_root.resolve(strict=True)
    sonic = args.sonic_root.resolve(strict=True)
    mounts = (args.camera_mounts_root or
              tools.parent / 'robosuite/robosuite/models/assets/robots/g1_dex3/camera_mounts').resolve(strict=True)
    roots = [(hb, 'payload/humanoidbench'), (tools, 'payload/robocasa-tools'),
             (sonic, 'payload/sonic'), (mounts, 'payload/robocasa-tools/_portable_assets/camera_mounts')]
    closure = Closure(roots)
    for scene in SCENES:
        for name in ('scene.xml', 'scene_g1.xml'):
            closure.xml(hb / 'scenes' / scene / name)
        closure.usd(hb / 'isaac_assets' / scene / 'dual_render.usdc', scene)
        for folder in ('scenes', 'isaac_assets', 'textures_baked'):
            closure.tree(hb / folder / scene, f'manifest {folder}/{scene}')
        closure.add(hb / 'source/blender_master' / (scene + '.blend'), 'export source hash')
    closure.add(hb / 'isaac_assets/source_looks.json', 'color management')
    # carb.settings loads this at runtime, outside USD's asset graph. Include
    # every LUT alongside the authored config and its Isaac AgX derivative.
    closure.tree(hb / 'source/blender_master/color_management', 'runtime OCIO configuration/LUT')
    closure.tree(hb / 'humanoidbench', 'native Python', '*.py')
    closure.tree(hb / 'tasks', 'task catalog', '*.json')
    closure.tree(hb / 'licenses', 'asset licenses')
    for name in ('pyproject.toml', 'requirements.txt', 'README.md'):
        closure.add(hb / name, 'native metadata')
    # The capture manifest hashes all these source patterns/config JSONs. Include
    # g1_* helpers as well, so lazy runtime imports have the same source version.
    for path in sorted(tools.glob('g1_*.py')):
        closure.add(path, 'G1 runtime source')
    for name in ('render_g1_deferred_dataset.py', 'g1_render_paths.py', 'build_g1_benchfer.py'):
        closure.add(tools / name, 'portable entry point')
    closure.tree(tools / 'configs', 'versioned configuration', '*.json')
    config = json.loads((tools / 'configs/g1_scene_appearance_profiles.json').read_text())

    def appearance_assets(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if key in {'texture_file', 'label_texture_file'}:
                    closure.add(tools / child, 'appearance texture')
                else:
                    appearance_assets(child)
        elif isinstance(value, list):
            for child in value:
                appearance_assets(child)

    appearance_assets(config)
    # The I06 handle is assembled at runtime, outside the authored XML/USD
    # dependency graphs. Its retained kickplate is also a sealed capture input.
    if (tools / 'g1_humanoidbench_door.py').is_file():
        closure.add(tools / 'assets/factory/I06_kickplate.obj', 'I06 door runtime asset')
    closure.tree(mounts, 'camera mount CAD/assets')
    closure.tree(sonic / 'gear_sonic_deploy/g1', 'SONIC robot XML/assets')
    closure.tree(sonic / 'legal', 'SONIC licenses')
    for path in (sonic / 'README.md', sonic / 'LICENSE'):
        if path.is_file():
            closure.add(path, 'SONIC provenance')
    templates = tools / 'benchfer-packaging'
    for name in TEMPLATES:
        if not (templates / name).is_file():
            raise FileNotFoundError(templates / name)
    rows = []
    for target, source in sorted(closure.files.items()):
        rows.append(dict(path=target, size=source.stat().st_size,
                         sha256=sha256(source), source=str(source),
                         reasons=sorted(closure.reasons[target])))
    # Source aliases are historical evidence keys; their existence is never a
    # server runtime fallback. Multiple spellings map to the same packaged root.
    map_rows = []
    seen = set()
    for raw, resolved, target in (
            (args.humanoidbench_root, hb, 'payload/humanoidbench'),
            (args.tools_root, tools, 'payload/robocasa-tools'),
            (args.sonic_root, sonic, 'payload/sonic'),
            (mounts, mounts, 'payload/robocasa-tools/_portable_assets/camera_mounts')):
        for source in (str(raw.absolute()), str(resolved)):
            if source not in seen:
                seen.add(source)
                map_rows.append(dict(source=source, target=target))
    path_map = dict(schema_version=1, kind='g1-render-path-map', roots=map_rows)
    counts = defaultdict(lambda: dict(files=0, bytes=0))
    for row in rows:
        category = '/'.join(row['path'].split('/')[:2])
        counts[category]['files'] += 1
        counts[category]['bytes'] += row['size']
    report = dict(schema_version=1, kind='g1-benchfer-build-plan', status='audited',
                  created_unix_s=time.time(), scenes=list(SCENES), tasks=40,
                  appearance_profiles=list(PROFILES), payload_files=len(rows),
                  payload_bytes=sum(row['size'] for row in rows), categories=dict(counts),
                  usd_dependencies=closure.usd_report, path_map=path_map,
                  excluded=['datasets/recordings', 'venvs', 'training checkpoints', 'logs',
                            'caches (UVs are regenerated)', 'secrets'], files=rows)
    return closure, report, path_map, templates


def build(args, closure, report, path_map, templates):
    destination = args.output_dir.absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise FileExistsError(f'Output must be absent or empty: {destination}')
    staging = Path(tempfile.mkdtemp(prefix='.' + destination.name + '-build-', dir=destination.parent))
    try:
        for row in report['files']:
            source, target = closure.files[row['path']], staging / row['path']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if target.stat().st_size != row['size'] or sha256(target) != row['sha256']:
                raise RuntimeError(f'Source changed during build/copy: {source}')
            target.chmod(0o755 if os.access(source, os.X_OK) else 0o644)
        for name in TEMPLATES:
            shutil.copyfile(templates / name, staging / name)
            (staging / name).chmod(0o755 if name.endswith('.sh') or name == 'verify.py' else 0o644)
        write_json(staging / 'path_map.json', path_map)
        # No source file is rewritten, including embedded absolute MJCF/USD
        # references. Runtime mappings generate private derived working layers.
        rows = []
        for path in sorted(staging.rglob('*')):
            if path.is_file():
                rows.append(dict(path=path.relative_to(staging).as_posix(),
                                 size=path.stat().st_size, sha256=sha256(path)))
        manifest = {key: report[key] for key in ('schema_version', 'scenes', 'tasks', 'appearance_profiles')}
        manifest.update(kind='g1-benchfer-package', created_unix_s=time.time(),
                        files=rows, total_files=len(rows), total_bytes=sum(r['size'] for r in rows),
                        data_included=False, source_bytes_preserved=True,
                        versions={'isaacsim': '5.1.0.0', 'mujoco': '3.3.1'},
                        compatibility='Exact capture source/config/asset SHA match required; historical mismatches are rejected')
        write_json(staging / 'manifest.json', manifest)
        # Atomic publication only after re-checking every source against the plan.
        for row in report['files']:
            source = closure.files[row['path']]
            if source.stat().st_size != row['size'] or sha256(source) != row['sha256']:
                raise RuntimeError(f'Source changed during build: {source}; freeze and retry')
        if destination.exists():
            destination.rmdir()
        os.replace(staging, destination)
        return manifest
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, required=True)
    parser.add_argument('--sonic-root', type=Path, required=True)
    parser.add_argument('--tools-root', type=Path, default=HERE)
    parser.add_argument('--camera-mounts-root', type=Path)
    parser.add_argument('--output-dir', type=Path, default=HERE.parent / 'benchfer')
    parser.add_argument('--audit-report', type=Path)
    parser.add_argument('--build', action='store_true', help='Copy the audited closure; default is read-only audit')
    args = parser.parse_args()
    closure, report, path_map, templates = collect(args)
    if args.audit_report:
        args.audit_report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.audit_report, report)
    if args.build:
        package = build(args, closure, report, path_map, templates)
        print(json.dumps(dict(status='built', output_dir=str(args.output_dir.absolute()),
                              files=package['total_files'], bytes=package['total_bytes'])))
    else:
        print(json.dumps({key: report[key] for key in
                          ('status', 'payload_files', 'payload_bytes', 'categories', 'usd_dependencies')}, indent=2))


if __name__ == '__main__':
    main()
