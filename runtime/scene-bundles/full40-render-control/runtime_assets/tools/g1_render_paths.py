"""Explicit read-only source relocation for immutable deferred recordings.

Only declared source roots may resolve; a missing packaged file never falls
back to the recording host. Original manifest/source/asset bytes are untouched.
"""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import xml.etree.ElementTree as ET


def load_path_map(path):
    return path if isinstance(path, RenderPathMap) else RenderPathMap(path)


class RenderPathMap:
    def __init__(self, path):
        self.path = Path(path).resolve()
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        value = json.loads(raw)
        if value.get('schema_version') != 1 or value.get('kind') != 'g1-render-path-map':
            raise ValueError('Unsupported render path map')
        self.roots = []
        for row in value.get('roots', []):
            source, target = PurePosixPath(row['source']), Path(row['target'])
            if not source.is_absolute() or '..' in source.parts or target.is_absolute() or '..' in target.parts:
                raise ValueError('Path map requires absolute source and contained relative target roots')
            destination = (self.path.parent/target).resolve()
            if not destination.is_relative_to(self.path.parent):
                raise ValueError('Path map target escapes package')
            if any(str(source) == original for original, _ in self.roots):
                raise ValueError('Duplicate source root')
            self.roots.append((str(source), destination))
        if not self.roots:
            raise ValueError('Empty render path map')
        self.roots.sort(key=lambda row: len(PurePosixPath(row[0]).parts), reverse=True)

    def resolve(self, source, *, require_file=False):
        source = PurePosixPath(str(source))
        if not source.is_absolute() or '..' in source.parts:
            raise ValueError(f'Expected absolute source path: {source}')
        for original, target in self.roots:
            if source.is_relative_to(original):
                result = (target/str(source.relative_to(original))).resolve()
                if not result.is_relative_to(target):
                    raise ValueError(f'Packaged symlink escapes mapped root: {source}')
                if require_file and not result.is_file():
                    raise FileNotFoundError(f'Mapped asset missing (no source fallback): {source} -> {result}')
                return result
        raise ValueError(f'Source path has no explicit mapping: {source}')

    def local(self, path, *, require_file=False):
        result = Path(path).resolve()
        if not any(result.is_relative_to(target) for _, target in self.roots):
            raise ValueError(f'Runtime asset escapes package roots: {path}')
        if require_file and not result.is_file():
            raise FileNotFoundError(result)
        return result

    def runtime_path(self, path, *, require_file=False):
        # Locally generated package paths are admitted only through explicit
        # target containment, never by trying an old existing source file.
        path = Path(path)
        if any(path.is_relative_to(target) for _, target in self.roots):
            return self.local(path, require_file=require_file)
        return self.resolve(path, require_file=require_file)

    def verify_manifest(self, manifest):
        for row in manifest['source_files']:
            path = self.resolve(row['path'], require_file=True)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if path.stat().st_size != row['size'] or digest != row['sha256']:
                raise ValueError(f'Mapped render source hash mismatch: {row["path"]} -> {path}; use a benchfer package matching this recording version')
        return dict(path_map=str(self.path), path_map_sha256=self.sha256,
                    source_count=len(manifest['source_files']))

    @contextmanager
    def dual_engine_paths(self, module):
        """Adapt DualEngine's sole absolute source_blend read, scoped to init."""
        previous = module.Path
        module.Path = lambda value: self.resolve(value, require_file=True)
        try:
            yield
        finally:
            module.Path = previous


def _rewrite_xml(root, mapper, base):
    compiler = root.find('compiler')
    directories = {} if compiler is None else dict(compiler.attrib)
    for parent in list(root.iter()):
        for node in list(parent):
            if node.tag == 'include':
                raw = Path(node.get('file'))
                path = mapper.runtime_path(raw if raw.is_absolute() else base/raw, require_file=True)
                included = ET.parse(path).getroot()
                _rewrite_xml(included, mapper, path.parent)
                index = list(parent).index(node)
                parent.remove(node)
                for child in reversed(list(included)):
                    parent.insert(index, child)
            elif 'file' in node.attrib:
                raw = Path(node.get('file'))
                directory = directories.get('meshdir' if node.tag == 'mesh' else 'texturedir', '')
                path = raw if raw.is_absolute() else base/directory/raw
                node.set('file', str(mapper.runtime_path(path, require_file=True)))
    if compiler is not None:
        compiler.attrib.pop('meshdir', None)
        compiler.attrib.pop('texturedir', None)
    return root


class _ModuleProxy:
    def __init__(self, module, **overrides):
        self._module, self._overrides = module, overrides
    def __getattr__(self, key):
        return self._overrides[key] if key in self._overrides else getattr(self._module, key)


def install_runtime(path_map, manifest, *, work_dir):
    """Install the same source-read adapters used by the real Isaac child.

    Call in a fresh process before constructing SceneEnv/camera mounts. The
    adapters only rewrite filenames in in-memory XML; model arrays stay native.
    """
    mapper = load_path_map(path_map)
    hb = mapper.resolve(manifest['humanoidbench_root'])
    sys.path.insert(0, str(hb))
    import humanoidbench.env as env_module
    if env_module.ROOT.resolve() != hb.resolve():
        raise ValueError('Cached humanoidbench module is from another root; use a fresh render process')
    import mujoco
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    derived_assets = work/'uv_cache'
    derived_assets.mkdir(exist_ok=True)
    class ModelFactory:
        def __getattr__(self, key): return getattr(mujoco.MjModel, key)
        def from_xml_path(self, path, *args, **kwargs):
            path = mapper.runtime_path(path, require_file=True)
            root = _rewrite_xml(ET.parse(path).getroot(), mapper, path.parent)
            return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'), *args, **kwargs)
        def from_xml_string(self, text, *args, **kwargs):
            root = _rewrite_xml(ET.fromstring(text), mapper, hb)
            # UV-only derived OBJ files are generated by the trusted runtime,
            # outside immutable payload roots. _rewrite_xml permits them below.
            return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'), *args, **kwargs)
    # Explicit extra local roots are only for our generated UV copies, not host
    # source fallback. They are never a manifest/source validation destination.
    original_runtime_path = mapper.runtime_path
    def runtime_asset(path, *, require_file=False):
        value = Path(path).resolve()
        if value.is_relative_to(derived_assets):
            if require_file and not value.is_file(): raise FileNotFoundError(value)
            return value
        return original_runtime_path(path, require_file=require_file)
    mapper.runtime_path = runtime_asset
    proxy = _ModuleProxy(mujoco, MjModel=ModelFactory())
    env_module.mujoco = proxy
    import g1_wrist_camera_mounts as wrist
    candidates = [Path(row['path']).parent for row in manifest['source_files']
                  if Path(row['path']).name == 'wrist_cameras.json']
    if len(candidates) != 1:
        raise ValueError('Manifest must bind exactly one wrist camera CAD root')
    wrist.MOUNTS = mapper.resolve(candidates[0])
    wrist.ROBOT = wrist.MOUNTS.parent
    import g1_humanoidbench_camera_mounts as camera
    camera.MOUNTS = wrist.MOUNTS
    camera.mujoco = proxy
    def parse_xml(path, *args, **kwargs):
        path = mapper.runtime_path(path, require_file=True)
        tree = ET.parse(path, *args, **kwargs)
        _rewrite_xml(tree.getroot(), mapper, path.parent)
        return tree
    camera.ET = _ModuleProxy(ET, parse=parse_xml)
    import g1_scene_appearance_mjcf as appearance
    appearance.CACHE = derived_assets
    return dict(humanoidbench_root=str(hb), camera_mounts=str(wrist.MOUNTS),
                path_map_sha256=mapper.sha256, generated_assets=str(derived_assets))


def prepare_usd_stage(source, work_dir, path_map):
    """Clone USD layers and rewrite typed asset references before stage open.

    This is a derived render input. All original USD/texture bytes are verified
    separately against the unchanged source manifest, then remain untouched.
    """
    from pxr import Sdf
    mapper = load_path_map(path_map)
    destination = Path(work_dir).resolve()/'usd_layers'
    destination.mkdir(parents=True, exist_ok=True)
    cache, report = {}, []
    def clone(path):
        path = mapper.runtime_path(path, require_file=True)
        identity = str(path)
        if identity in cache: return cache[identity]
        original = Sdf.Layer.FindOrOpen(identity)
        if original is None: raise ValueError(f'Cannot read USD layer: {path}')
        output = destination/(hashlib.sha256(identity.encode()).hexdigest()[:20]+'.usdc')
        layer = Sdf.Layer.CreateNew(str(output))
        layer.TransferContent(original)
        cache[identity] = str(output)
        changed = 0
        def asset(raw, composition=False):
            nonlocal changed
            if not raw: return raw
            if raw.startswith(('http:', 'https:', 'omniverse:', 'file:')) or '<UDIM>' in raw:
                raise ValueError(f'Unsupported remote/template USD asset; package explicitly: {raw}')
            value = Path(raw)
            resolved = mapper.runtime_path(value if value.is_absolute() else path.parent/value, require_file=True)
            changed += int(str(resolved) != raw)
            return clone(resolved) if composition else str(resolved)
        def remap(value):
            if isinstance(value, Sdf.AssetPath):
                return True, Sdf.AssetPath(asset(value.path))
            if type(value).__name__ == 'AssetPathArray':
                return True, type(value)([Sdf.AssetPath(asset(v.path)) for v in value])
            if isinstance(value, (Sdf.ReferenceListOp, Sdf.PayloadListOp)):
                result = type(value)()
                fields = ('explicitItems',) if value.isExplicit else ('addedItems','prependedItems','appendedItems','deletedItems','orderedItems')
                for field in fields:
                    entries = []
                    for item in getattr(value, field):
                        target = asset(item.assetPath, True) if item.assetPath else ''
                        entries.append(Sdf.Reference(target,item.primPath,item.layerOffset,item.customData)
                                       if isinstance(item,Sdf.Reference) else Sdf.Payload(target,item.primPath,item.layerOffset))
                    setattr(result,field,entries)
                return True, result
            if isinstance(value, dict):
                result, touched = {}, False
                for key, item in value.items():
                    edit, new = remap(item);result[key]=new;touched |= edit
                return touched, result
            return False, value
        def visit(spec_path):
            spec = layer.GetObjectAtPath(spec_path)
            if spec is None: return
            for field in spec.ListInfoKeys():
                if field == 'subLayers': continue
                edit, value = remap(spec.GetInfo(field))
                if edit: spec.SetInfo(field, value)
        layer.Traverse(Sdf.Path.absoluteRootPath, visit)
        layer.subLayerPaths = [asset(value, True) for value in original.subLayerPaths]
        layer.Save()
        report.append(dict(source=str(path), derived=str(output), remapped_asset_paths=changed,
                           source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           derived_sha256=hashlib.sha256(output.read_bytes()).hexdigest()))
        return str(output)
    stage_path = clone(source)
    return dict(stage_path=stage_path, layers=report, path_map_sha256=mapper.sha256)
