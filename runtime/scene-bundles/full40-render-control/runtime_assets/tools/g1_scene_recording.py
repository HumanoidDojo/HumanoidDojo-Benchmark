"""Versioned, CPU-only producer protocol for rendering saved scene states.

This records poses, not a physics resimulation checkpoint. The immutable run
manifest identifies the exact model/assets; each snapshot carries the complete
existing render-state packet (all qpos/qvel and whiteboard erasure flags).
"""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import time
import xml.etree.ElementTree as ET


SCHEMA_VERSION = 1
MANIFEST_NAME = 'deferred_render_manifest.json'
COMPLETE_NAME = 'deferred_render_complete.json'
MAX_PACKET_BYTES = 1_000_000
HERE = Path(__file__).resolve().parent


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def process_start_ticks(pid=None):
    """Linux process identity, including start time to reject PID reuse."""
    try:
        # comm may contain spaces/parentheses; fields after its final ')' start
        # at proc stat field 3, so starttime (field 22) is index 19 here.
        return int(Path(f'/proc/{pid or os.getpid()}/stat').read_text().rsplit(')', 1)[1].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def camera_metadata(*, wrists=True, fps=20, scene=None, task=None):
    """Same nominal virtual rigs as the live Isaac camera publisher; no GL."""
    from g1_humanoidbench_cameras import camera_rigs, camera_fovy, camera_up
    from g1_humanoidbench_camera_mounts import CONFIG
    metadata = {}
    for name, (body, eye, direction) in camera_rigs(wrists, scene=scene, task=task).items():
        fovy = float(camera_fovy(name, scene=scene, task=task))
        metadata[name] = {
            'renderer': 'Isaac Sim RTX', 'usd_camera': '/World/TeleopCameras/' + name,
            'parent_body': body, 'position_in_parent_m': list(eye),
            'forward_in_parent': list(direction), 'up_in_parent': list(camera_up(name)),
            'resolution': [640, 480], 'horizontal_aperture_mm': 24.,
            'vertical_aperture_mm': 18.,
            'focal_length_mm': 18. / (2 * math.tan(math.radians(fovy) / 2)),
            'fovy_deg': fovy, 'requested_fps': fps,
            'calibration': 'nominal virtual rig; not measured hardware calibration',
        }
        if name.endswith('_wrist'):
            metadata[name]['hardware_reference'] = {key: CONFIG[key] for key in (
                'profile', 'source_commit', 'device', 'optical_model', 'alignment_method')}
    return metadata


def model_dimensions(model):
    return {name: int(getattr(model, name)) for name in (
        'nq', 'nv', 'nu', 'nbody', 'njnt', 'ngeom', 'nmesh', 'nmat', 'ntex',
        'nflex', 'nflexvert', 'nflexelem')}


def model_fingerprint(model):
    """Render topology/assets, independent of adapter dynamics and pose edits.

    body_pos/body_quat, erasure alpha and physics parameters can change on
    reset or through the SONIC adapter. They are intentionally not compared to
    a renderer-only model. Source/config hashes protect their authored setup.
    """
    import numpy as np
    digest = hashlib.sha256(json.dumps(model_dimensions(model), sort_keys=True).encode())
    fields = (
        'names', 'body_parentid', 'body_jntadr', 'body_jntnum',
        'jnt_type', 'jnt_bodyid', 'jnt_qposadr', 'jnt_dofadr',
        'geom_bodyid', 'geom_type', 'geom_dataid', 'geom_matid',
        'geom_size', 'geom_pos', 'geom_quat',
        'mesh_vertadr', 'mesh_vertnum', 'mesh_faceadr', 'mesh_facenum',
        'mesh_vert', 'mesh_face', 'mesh_texcoord', 'mesh_facetexcoord',
        'mat_rgba', 'mat_shininess', 'mat_specular', 'mat_roughness',
        'mat_texid', 'tex_data', 'flex_vertbodyid', 'flex_elem',
    )
    for name in fields:
        value = np.asarray(getattr(model, name))
        digest.update(name.encode() + b'\0' + value.dtype.str.encode())
        digest.update(json.dumps(value.shape).encode() + value.tobytes())
    return digest.hexdigest()


def _asset_files(env, args):
    """Hash local sources and referenced MJCF assets without copying originals."""
    root, sonic = Path(args.humanoidbench_root), Path(args.sonic_root)
    paths = set()

    def add(path):
        path = Path(path).resolve()
        if path.is_file():
            paths.add(path)

    def xml_assets(path):
        path = Path(path).resolve()
        if path in paths:
            return
        add(path)
        tree = ET.parse(path).getroot()
        compiler = tree.find('compiler')
        for node in tree.findall('include'):
            xml_assets(path.parent / node.get('file'))
        for node in tree.findall('asset/*'):
            if not node.get('file'):
                continue
            directory = '' if compiler is None else compiler.get(
                'meshdir' if node.tag == 'mesh' else 'texturedir', '')
            add(path.parent / directory / node.get('file'))

    xml_assets(env.xml_path)
    for folder in (root / 'scenes' / env.scene, root / 'isaac_assets' / env.scene,
                   root / 'textures_baked' / env.scene):
        if folder.is_dir():
            for path in folder.rglob('*'):
                add(path)
    add(root / 'source/blender_master' / (env.scene + '.blend'))
    add(root / 'isaac_assets/source_looks.json')
    add(root / 'tasks/catalog40.json')
    add(sonic / 'gear_sonic_deploy/g1/g1_29dof_with_hand.xml')
    for path in (root / 'humanoidbench').rglob('*.py'):
        add(path)
    for pattern in ('g1_humanoidbench*.py', 'g1_scene_*.py'):
        for path in HERE.glob(pattern):
            add(path)
    for pattern in ('g1_scoring*.py', 'g1_task_scoring.py', 'g1_motion_quality*.py', 'g1_equal_quality.py', 'g1_recoverable_deviations.py'):
        for path in HERE.glob(pattern):
            add(path)
    add(HERE / 'g1_factory_scoring_backend.py')
    add(HERE / 'factory_scoring_20261123/__init__.py')
    add(HERE / 'g1_r10_cart_scoring.py')
    from factory_scoring_20261123 import uses_updated_scoring
    if uses_updated_scoring(env.scene, (env.task or {}).get('id')):
        add(HERE / 'g1_factory_scoring_backend.py')
        add(HERE / 'g1_factory_parts_camera.py')
        for path in (HERE / 'factory_scoring_20261123').rglob('*'):
            if path.suffix in ('.py', '.json'):
                add(path)
    add(HERE / 'render_g1_deferred_dataset.py')
    add(HERE / 'g1_render_paths.py')
    add(HERE / 'appearance_randomization.py')
    for path in (HERE / 'configs').glob('*.json'):
        add(path)
    if (env.task or {}).get('horizontal_door_handle'):
        from g1_humanoidbench_door import KICKPLATE
        add(KICKPLATE)
    from g1_humanoidbench_camera_mounts import MOUNTS
    for path in MOUNTS.rglob('*'):
        add(path)
    # Profile texture paths are resolved by apply_mujoco before this runs.
    for correction in getattr(env, 'scene_appearance', {}).get('materials', {}).values():
        for key in ('texture_file', 'label_texture_file'):
            if correction.get(key):
                add(correction[key])
    for variant in getattr(env, 'appearance_variants', {}).values():
        for correction in variant['scene_appearance'].get('materials', {}).values():
            for key in ('texture_file', 'label_texture_file'):
                if correction.get(key):
                    add(correction[key])
    return [{'path': str(path), 'size': path.stat().st_size, 'sha256': file_sha256(path)}
            for path in sorted(paths)]


def write_manifest(env, args):
    """Write once; return (absolute path, exact file sha256, parsed manifest)."""
    metadata = camera_metadata(wrists=args.capture_wrist_cameras, fps=args.capture_camera_fps,
                               scene=env.scene, task=(env.task or {}).get('id', args.task))
    manifest = {
        'schema_version': SCHEMA_VERSION, 'kind': 'deferred_scene_render',
        'scene': env.scene, 'task': (env.task or {}).get('id', args.task),
        'humanoidbench_root': str(Path(args.humanoidbench_root).resolve()),
        'sonic_root': str(Path(args.sonic_root).resolve()),
        'factory_background_physics': args.factory_background_physics,
        'physics_profile': (env.task or {}).get('physics_profile', {}),
        'appearance_profile': getattr(args, 'appearance_profile', 'original'),
        'scene_appearance': getattr(env, 'scene_appearance', {'profile': 'original'}),
        'camera_metadata': metadata, 'camera_names': list(metadata),
        # Freeze render-only task aids so future config edits cannot add them
        # to older recordings. Missing keys in historical manifests mean off.
        'task_visualizations': {
            'scanner_ray': (env.task or {}).get('scanner_ray_visual', {}),
        },
        'capture_tick_hz': 50, 'sequence_semantics': 'teleop pump; includes frozen/status samples',
        'state_encoding': 'g1_humanoidbench_bridge.encode_state little-endian float64',
        'state_fields': ['qpos_all', 'qvel_all', 'whiteboard_erased'],
        'contact_information_scope': getattr(env, 'contact_information_scope', 'all'),
        'whiteboard_count': len(env.whiteboard.erased),
        'model_dimensions': model_dimensions(env.model),
        'model_fingerprint': model_fingerprint(env.model),
        'model_fingerprint_scope': 'render topology/assets; excludes adapter dynamics and mutable body poses',
        'source_files': _asset_files(env, args),
        'producer': {'pid': os.getpid(), 'proc_start_ticks': process_start_ticks()},
        'created_unix_s': time.time(),
    }
    path = (Path(args.output_dir) / MANIFEST_NAME).resolve()
    if getattr(env, 'appearance_policy', None) == 'random_per_reset':
        manifest['appearance_policy'] = env.appearance_policy
        manifest['appearance_variants'] = env.appearance_variants
    raw = (json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode()
    with path.open('xb') as stream:
        stream.write(raw)
    # Match live camera metadata provenance, even though no images exist yet.
    with (path.parent / 'capture_cameras.json').open('x') as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
    return path, hashlib.sha256(raw).hexdigest(), manifest


def validate_manifest(manifest, env=None, *, verify_files=True, path_map=None):
    """Validate saved sources and optional reconstructed model; return manifest."""
    if manifest.get('schema_version') != SCHEMA_VERSION or manifest.get('kind') != 'deferred_scene_render':
        raise ValueError('Unsupported deferred scene manifest')
    if not manifest.get('source_files') or not manifest.get('camera_names'):
        raise ValueError('Deferred manifest lacks source or camera evidence')
    if set(manifest['camera_names']) != set(manifest['camera_metadata']):
        raise ValueError('Deferred manifest camera names do not match metadata')
    if verify_files and path_map is not None:
        from g1_render_paths import load_path_map
        load_path_map(path_map).verify_manifest(manifest)
    elif verify_files:
        for row in manifest['source_files']:
            path = Path(row['path'])
            if not path.is_file() or path.stat().st_size != row['size'] or file_sha256(path) != row['sha256']:
                raise ValueError(f'Deferred render source changed or missing: {path}')
    if env is not None:
        if env.scene != manifest['scene'] or (env.task or {}).get('id') != manifest['task']:
            raise ValueError('Deferred scene/task mismatch')
        expected = manifest
        if manifest.get('appearance_policy') == 'random_per_reset':
            profile = getattr(env, 'scene_appearance', {}).get('profile')
            expected = manifest.get('appearance_variants', {}).get(profile)
            if expected is None:
                raise ValueError('Renderer appearance is not a declared capture variant')
        if model_dimensions(env.model) != expected['model_dimensions'] or model_fingerprint(env.model) != expected['model_fingerprint']:
            raise ValueError('Deferred render model fingerprint mismatch')
        if len(env.whiteboard.erased) != expected['whiteboard_count']:
            raise ValueError('Deferred whiteboard layout mismatch')
    return manifest


def load_manifest(path, expected_sha256=None, *, verify_files=True, path_map=None):
    raw = Path(path).read_bytes()
    if expected_sha256 is not None and hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError('Deferred manifest sha256 mismatch')
    return validate_manifest(json.loads(raw), verify_files=verify_files, path_map=path_map)


def scene_snapshot(env, epoch, status, sequence, manifest_path, manifest_sha256):
    from g1_humanoidbench_bridge import encode_state
    raw = encode_state(env, epoch, status, sequence)
    meta_size, = struct.unpack('!I', raw[:4])
    meta = json.loads(raw[4:4 + meta_size])
    return {
        'schema_version': SCHEMA_VERSION, 'epoch': epoch, 'sequence': sequence,
        'source_unix_s': meta['source_unix_s'], 'sim_time': meta['sim_time'],
        'state_b64': base64.b64encode(raw).decode('ascii'),
        'state_sha256': hashlib.sha256(raw).hexdigest(),
        'layout_deleted': sorted(int(x) for x in getattr(env, 'layout_deleted', ())),
        'manifest_path': str(manifest_path), 'manifest_sha256': manifest_sha256,
        'appearance_profile': getattr(env, 'scene_appearance', {}).get('profile', 'original'),
    }


def decode_scene_snapshot(snapshot):
    """Validate outer/encoded state identity and digest; return encode_state bytes."""
    if snapshot.get('schema_version') != SCHEMA_VERSION:
        raise ValueError('Unsupported scene snapshot schema')
    text = snapshot.get('state_b64', '')
    if not isinstance(text, str) or not text or len(text) > MAX_PACKET_BYTES:
        raise ValueError('Missing or oversized scene snapshot')
    try:
        raw = base64.b64decode(text, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError('Invalid scene snapshot base64') from exc
    if hashlib.sha256(raw).hexdigest() != snapshot.get('state_sha256'):
        raise ValueError('Scene snapshot sha256 mismatch')
    if len(raw) < 4:
        raise ValueError('Truncated scene snapshot')
    n_meta, = struct.unpack('!I', raw[:4])
    if not 0 < n_meta <= 4096 or len(raw) < 4 + n_meta or (len(raw) - 4 - n_meta) % 8:
        raise ValueError('Invalid scene snapshot framing')
    meta = json.loads(raw[4:4 + n_meta])
    for key in ('epoch', 'sequence', 'source_unix_s', 'sim_time'):
        if meta.get(key) != snapshot.get(key):
            raise ValueError('Scene snapshot identity mismatch: ' + key)
    if not isinstance(meta['epoch'], str) or not meta['epoch'] or type(meta['sequence']) is not int or meta['sequence'] < 0:
        raise ValueError('Invalid scene snapshot epoch/sequence')
    if not all(math.isfinite(float(meta[key])) for key in ('source_unix_s', 'sim_time')):
        raise ValueError('Nonfinite scene snapshot timestamp')
    if not isinstance(snapshot.get('layout_deleted'), list) or any(type(x) is not int or x < 0 for x in snapshot['layout_deleted']):
        raise ValueError('Invalid deleted layout body IDs')
    # Avoid a numpy dependency in relay/metadata consumers.
    if not all(math.isfinite(x[0]) for x in struct.iter_unpack('<d', raw[4 + n_meta:])):
        raise ValueError('Nonfinite scene snapshot state')
    return raw


def check_packet_size(payload, sock=None):
    """Do not silently truncate/drop an oversized full-scene datagram."""
    import socket
    limit = MAX_PACKET_BYTES
    if sock is not None:
        # Linux AF_UNIX datagrams are bounded by SO_SNDBUF minus overhead.
        limit = min(limit, max(1, sock.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF) - 64))
    if len(payload) > limit:
        raise ValueError(f'Scene/tactile packet is {len(payload)} bytes; safe datagram limit is {limit}. '
                         'Use a larger supported socket buffer or a framed archival transport; scene state was not sent.')


def seal_run(manifest_path, manifest_sha256, status):
    """Separate completion evidence; never rewrite the immutable manifest."""
    path = Path(manifest_path).parent / COMPLETE_NAME
    record = {'schema_version': SCHEMA_VERSION, 'manifest_sha256': manifest_sha256,
              'status': 'sealed', 'simulation_status': status, 'completed_unix_s': time.time(),
              'producer': {'pid': os.getpid(), 'proc_start_ticks': process_start_ticks()}}
    with path.open('x') as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    return path
