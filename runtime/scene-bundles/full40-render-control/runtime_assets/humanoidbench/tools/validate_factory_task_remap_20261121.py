"""Prove the factory task-ID correction changed metadata and no physical assets."""
from pathlib import Path
import hashlib
import json
from pxr import Usd, UsdGeom, UsdPhysics

ROOT = Path(__file__).resolve().parents[1]
BEFORE = Path('/home/wbc/projects/humanoidbench_backups/task_ids_left_parts_20261121_before/humanoidbench')
OUT = ROOT / 'artifacts/task_expansion_20261121/factory'
MAP = {'I14': 'I11', 'I15': 'I12', 'I16': 'I13'}
RETIRED = {'I14', 'I15', 'I16'}

def read(root, path):
    return json.loads((root / path).read_text())

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

old = read(BEFORE, 'isaac_assets/factory/authoring_manifest.json')
new = read(ROOT, 'isaac_assets/factory/authoring_manifest.json')
keys = ['bodies', 'collision_meshes', 'catalog', 'contact_exclusions', 'joint_couplings', 'size', 'changes']
equal = {key: old[key] == new[key] for key in keys}
assert all(equal.values()), equal
xmls = {p: (BEFORE/p).read_bytes() == (ROOT/p).read_bytes() for p in ['scenes/factory/scene.xml', 'scenes/factory/scene_g1.xml']}
assert all(xmls.values()), xmls
prior = read(BEFORE, 'scenes/factory/task40_authoring.json')
current = read(ROOT, 'scenes/factory/task40_authoring.json')
fields = ['resets', 'goals', 'robot_spawns', 'layout_overrides', 'joint_resets']
metadata_checks = {}
for field in fields:
    original, corrected = prior.get(field, {}), current.get(field, {})
    assert not RETIRED.intersection(corrected), (field, corrected.keys())
    for i in range(1, 11):
        key = f'I{i:02d}'
        assert original.get(key) == corrected.get(key), (field, key)
    for former, present in MAP.items():
        assert original.get(former) == corrected.get(present), (field, former, present)
    metadata_checks[field] = True
source = digest(ROOT/'source/blender_master/factory.blend')
assert source == new['source_sha256'] == current['source_sha256']
interactions = read(ROOT, 'isaac_assets/factory/native_interactions.json')
dual = read(ROOT, 'isaac_assets/factory/dual_render.json')
assert interactions['source_sha256'] == source == dual['source_sha256']
assert dual['native_sha256'] == digest(ROOT/'isaac_assets/factory/native.usdc')
assert interactions['wheel_friction_approximation'] == read(BEFORE, 'isaac_assets/factory/native_interactions.json')['wheel_friction_approximation']
stage = Usd.Stage.Open(str(ROOT/'isaac_assets/factory/native.usdc'))
for row in interactions['wheel_friction_approximation']['joints']:
    drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath(row['joint']), 'angular')
    assert drive.GetStiffnessAttr().Get() == 0
    assert drive.GetTargetVelocityAttr().Get() == 0
    assert drive.GetDampingAttr().Get() == 1
    assert abs(drive.GetMaxForceAttr().Get() - row['source_frictionloss_nm']) < 1e-8

# A task-metadata save must preserve the rendered surfaces as well as the
# common physics manifest. Compare exact points/topology/normals/UVs and world
# transforms across authored, independent native, and dual-render USD stages.
usd_visual = {}
for filename in ['authored.usdc', 'native.usdc', 'dual_render.usdc']:
    old_stage = Usd.Stage.Open(str(BEFORE/'isaac_assets/factory'/filename))
    new_stage = Usd.Stage.Open(str(ROOT/'isaac_assets/factory'/filename))
    old_meshes = {str(p.GetPath()): p for p in old_stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    new_meshes = {str(p.GetPath()): p for p in new_stage.Traverse() if p.IsA(UsdGeom.Mesh)}
    assert set(old_meshes) == set(new_meshes), (filename, 'mesh paths')
    old_cache, new_cache = UsdGeom.XformCache(), UsdGeom.XformCache()
    for path, old_prim in old_meshes.items():
        new_prim = new_meshes[path]
        for attribute in ['points', 'faceVertexCounts', 'faceVertexIndices', 'normals',
                          'primvars:st', 'extent', 'subdivisionScheme', 'doubleSided']:
            assert old_prim.GetAttribute(attribute).Get() == new_prim.GetAttribute(attribute).Get(), (filename, path, attribute)
        assert old_cache.GetLocalToWorldTransform(old_prim) == new_cache.GetLocalToWorldTransform(new_prim), (filename, path, 'world transform')
    usd_visual[filename] = {'mesh_paths_equal': True, 'mesh_geometry_attributes_exactly_equal': True,
                            'world_transforms_exactly_equal': True, 'meshes': len(old_meshes)}

captures = []
for row in read(BEFORE, 'artifacts/task_expansion_20261121/isaac_rtx_validation.json'):
    if row.get('scene') == 'factory':
        captures.append({'image': row['image'], 'captured_source_sha256': row['source_blend_sha256'],
                         'captured_image_sha256': row['image_sha256'],
                         'backup_image_sha256_matches': digest(BEFORE/row['image']) == row['image_sha256'],
                         'provenance': 'Original capture hashes preserved from correction backup; no claim these were captured from the corrected metadata source.'})
assert all(c['backup_image_sha256_matches'] for c in captures)
summary = []
for task, typ in [('I11', 4), ('I12', 5), ('I13', 6)]:
    assert set(current['resets'][task]) == {f'F31_part_{typ}_{n}' for n in range(3)}
    assert set(current['goals'][task]['placement']) == {f'F32_bin_{typ}'}
    summary.append({'task': task, 'part_type': typ, 'source_bin': f'F31_bin_{typ}',
                    'candidates': list(current['resets'][task]), 'destination_bin': f'F32_bin_{typ}',
                    'robot_spawn': current['robot_spawns'][task], 'goal': current['goals'][task]})
report = {'all_passed': True, 'scope': __doc__.strip(), 'before_backup': str(BEFORE),
          'previous_source_sha256': old['source_sha256'], 'current_source_sha256': source,
          'physical_manifest_fields_exactly_equal': equal, 'usd_visual_mesh_equivalence': usd_visual, 'body_count': len(new['bodies']),
          'mujoco_exports_byte_identical': xmls, 'task_metadata_fields_correctly_remapped': metadata_checks,
          'I01_I10_metadata_unchanged': True, 'I14_I16_metadata_removed': True,
          'wheel_drive_approximation_unchanged': True, 'source_hash_bindings_match': True,
          'native_sha256': dual['native_sha256'], 'task_mapping': summary,
          'original_factory_render_captures_preserved': captures}
(OUT/'task_remap_equivalence.json').write_text(json.dumps(report, indent=2))
print(json.dumps({'all_passed': True, 'source_sha256': source, 'bodies_exactly_equal': len(new['bodies']), 'task_mapping': summary, 'proof': str(OUT/'task_remap_equivalence.json')}))
