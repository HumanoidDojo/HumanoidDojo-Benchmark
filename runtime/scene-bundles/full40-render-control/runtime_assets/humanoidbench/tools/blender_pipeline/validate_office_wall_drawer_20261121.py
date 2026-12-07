"""Original fascia preservation and explicitly authorized handle redesign proof."""
from pathlib import Path
import bpy
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BACKUP = Path('/home/wbc/projects/humanoidbench_backups/deep_bins_wood_desk_20261121_before')
NAMES = ['Drawer front','Drawer front.001','Drawer handle','Drawer handle.001']


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def plain(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    try:
        return [plain(x) for x in value]
    except TypeError:
        return str(value)


def snapshot(path):
    bpy.ops.wm.open_mainfile(filepath=str(path), load_ui=False, use_scripts=False)
    bpy.context.view_layer.update()
    result = {}
    for name in NAMES:
        o = bpy.data.objects[name]
        mesh = o.data
        materials = []
        for mat in mesh.materials:
            nodes = []
            for node in mat.node_tree.nodes:
                nodes.append({'name': node.name, 'type': node.bl_idname,
                              'inputs': {i.name: plain(i.default_value) for i in node.inputs if hasattr(i, 'default_value')},
                              'image': node.image.filepath if hasattr(node, 'image') and node.image else None})
            links = [(l.from_node.name, l.from_socket.name, l.to_node.name, l.to_socket.name) for l in mat.node_tree.links]
            materials.append({'name': mat.name, 'nodes': nodes, 'links': links})
        vertices = [list(v.co) for v in mesh.vertices]
        topology = [{'vertices': list(p.vertices), 'material_index': p.material_index} for p in mesh.polygons]
        uv = {layer.name: [list(item.uv) for item in layer.data] for layer in mesh.uv_layers}
        world_vertices = [list(o.matrix_world @ v.co) for v in mesh.vertices]
        fixture=next(x for x in bpy.context.scene.objects if x.get('task_instance')=='Printer credenza')
        fixture_vertices=np.asarray([list(fixture.matrix_world.inverted()@o.matrix_world@v.co)for v in mesh.vertices])
        result[name] = {
            'parent': o.parent.name,
            'mesh_datablock': mesh.name,
            'mesh_vertices_sha256': digest(vertices),
            'topology_material_indices_sha256': digest(topology),
            'uv_sha256': digest(uv),
            'material_binding_and_shader_sha256': digest(materials),
            'material_slots': [m.name for m in mesh.materials],
            'vertex_count': len(vertices), 'polygon_count': len(topology),
            'world_matrix': [list(row) for row in o.matrix_world],
            'world_vertices': world_vertices,
            'fixture_local_bounds_m':[fixture_vertices.min(axis=0).tolist(),fixture_vertices.max(axis=0).tolist()],
        }
    return result


before = snapshot(BACKUP / 'source/blender_master/office.blend')
after = snapshot(ROOT / 'source/blender_master/office.blend')
results = {}
for name in NAMES:
    a, b = before[name], after[name]
    unchanged = {k: a[k] == b[k] for k in ['mesh_vertices_sha256', 'topology_material_indices_sha256', 'uv_sha256', 'material_binding_and_shader_sha256', 'material_slots']}
    delta = float(np.max(np.abs(np.array(a['world_vertices']) - np.array(b['world_vertices'])))) if len(a['world_vertices'])==len(b['world_vertices']) else None
    if name.startswith('Drawer front'):
        assert all(unchanged.values()), (name, unchanged)
        assert delta < 1e-6, (name, delta)
    else:
        assert unchanged['material_binding_and_shader_sha256'] and unchanged['material_slots']
        assert not unchanged['mesh_vertices_sha256'],'Handle must be an actual geometry change'
        bounds=np.asarray(b['fixture_local_bounds_m']);assert abs(bounds[1,0]-bounds[0,0]-.180)<1e-6
    assert a['parent']=='Printer credenza' and b['parent']==('O_desk_right_drawer'if name.endswith('.001')else'Printer credenza')
    for row in [a, b]:
        row.pop('world_vertices')
    results[name] = {'before': a, 'after': b, 'unchanged': unchanged,
                     'max_world_vertex_difference_m': delta,
                     'authorized_geometry_redesign':name.startswith('Drawer handle'),
                     'status': 'passed'}
report = {'status': 'passed', 'scope': 'Both original oak fascias retain mesh, UV, shader and closed world geometry. Both original handle objects deliberately become matching compact180mm rounded charcoal U-pulls with20mm grip and140x55mm openings; original dark shader retained. Handle mesh/UV/world geometry intentionally changed and explicitly reported.',
          'backup_source': str(BACKUP / 'source/blender_master/office.blend'),
          'source': str(ROOT / 'source/blender_master/office.blend'),
          'source_sha256': hashlib.sha256((ROOT / 'source/blender_master/office.blend').read_bytes()).hexdigest(),
          'results': results}
out = ROOT / 'artifacts/task_expansion_20261121/office_original_drawer_appearance_proof.json'
out.write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
