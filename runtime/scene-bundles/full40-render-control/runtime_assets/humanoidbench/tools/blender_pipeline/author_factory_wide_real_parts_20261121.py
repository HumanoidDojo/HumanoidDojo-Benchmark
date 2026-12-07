"""Author broad, shallow Euro-style trays with genuine imported industrial CAD.

The existing three factory parts remain on the right; IPD sprockets, manifolds,
and bridge brackets occupy the left. Every part lies flat in a single layer.
One original-size cart carries a single shared receiving tray. This recipe is
idempotent: it replaces only F31/F32 assets and writes absolute world poses.
"""
from pathlib import Path
import bpy
import json
import math
import hashlib
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'source/blender_master/factory.blend'
OUT = ROOT/'artifacts/receiver_support_drawer_gap_20261121/factory'
OUT.mkdir(parents=True, exist_ok=True)
CAD = ROOT/'asset_library/factory_ipd_parts'
TAG = 'hb_factory_wide_real_parts_20261121'
WIDTH, DEPTH, BASE = .37, .60, .006
SOURCE_X, SOURCE_Z = 8.66, .7705
CART_POSITION = (7., 2.45, .0005)
bpy.ops.wm.open_mainfile(filepath=str(SOURCE), load_ui=False, use_scripts=False)
scene = bpy.context.scene
old_fields = {key: json.loads(scene.get(key, '{}')) for key in
              ['hb_task40_resets', 'hb_task40_goals', 'hb_task40_robot_spawns',
               'hb_layout_overrides', 'hb_task40_joint_resets']}
remove = set()
for ob in scene.objects:
    if str(ob.get('task_instance', '')).startswith(('F31_', 'F32_')):
        remove.update([ob, *ob.children_recursive])
for ob in remove:
    bpy.data.objects.remove(ob, do_unlink=True)
objects = {str(o.get('task_instance')): o for o in scene.objects if o.get('sim_body')}
materials = {name: bpy.data.materials[name] for name in ['blue', 'steel', 'aluminum', 'dark', 'paper']}
pp = bpy.data.materials.get('Factory tray blue polypropylene')
if pp is None:
    pp = materials['blue'].copy()
    pp.name = 'Factory tray blue polypropylene'
pp_node = pp.node_tree.nodes.get('Principled BSDF')
pp_node.inputs['Base Color'].default_value = materials['blue'].node_tree.nodes.get('Principled BSDF').inputs['Base Color'].default_value
pp_node.inputs['Metallic'].default_value = 0.
pp_node.inputs['Roughness'].default_value = .4
materials['bin_pp_blue'] = pp
cad_index = json.loads((CAD/'index.json').read_text())
cad_objects = {n: json.loads((ROOT/cad_index['objects'][str(n)]['asset_file']).read_text()) for n in [8, 11, 20]}


def tag(ob):
    ob[TAG] = True
    return ob


def empty(name, mass=None, parent=None):
    ob = tag(bpy.data.objects.new(name, None))
    scene.collection.objects.link(ob)
    ob.parent = parent
    ob['sim_body'] = True
    ob['task_instance'] = name
    ob['hb_body_id'] = name
    ob['hb_friction'] = (1.05, .01, .0005)
    if mass is not None:
        ob['mass'] = mass
    return ob


def cube(root, name, dims, pos, material='bin_pp_blue', collision=True, bevel=.002):
    bpy.ops.mesh.primitive_cube_add(size=1)
    ob = tag(bpy.context.object)
    ob.name = root.name+'__'+name
    ob.parent = root
    ob.location = pos
    ob.scale = dims
    ob.data.materials.append(materials[material])
    if not collision:
        ob['hb_no_collision'] = True
    if bevel:
        # Apply scale before the edge radius so radius is in real meters.
        for vertex in ob.data.vertices:
            vertex.co = Vector(tuple(vertex.co[i]*dims[i] for i in range(3)))
        ob.scale = (1, 1, 1)
        mod = ob.modifiers.new('Molded radiused edges', 'BEVEL')
        mod.width = bevel
        mod.segments = 3
    return ob


def tray(name, pos, effective_depth, parent=None):
    root = empty(name, mass=1.25 if parent else .8, parent=parent)
    root.location = pos
    root.rotation_euler.z = -math.pi/2
    root['asset_id'] = 'wide_shallow_euro_style_tray'
    root['bin_style_reference'] = 'Utz RAKO 600x400x75/120 mm shallow Euro container; benchmark 600x370 mm adaptation, not manufacturer CAD'
    root['bin_style_reference_url'] = 'https://www.utzgroup.de/geschlossener-eurobehaelter-600-400-120-mm-blau/'
    root['bin_outer_width_m'] = WIDTH
    root['bin_outer_depth_m'] = DEPTH
    root['base_thickness_m'] = BASE
    root['bin_effective_depth_m'] = effective_depth
    root['bin_floor_z_m'] = BASE
    root['bin_rim_z_m'] = BASE+effective_depth
    root['bin_inner_bounds'] = json.dumps({'local_min': [-.171, -.286, BASE],
                                         'local_max': [.171, .286, BASE+effective_depth]})
    height = BASE+effective_depth
    cube(root, 'Smooth continuous floor', (WIDTH-.008, DEPTH-.008, BASE), (0, 0, BASE/2), bevel=.003)
    for sign in [-1, 1]:
        cube(root, f'Smooth inner side {sign}', (.0045, DEPTH-.018, height),
             (sign*(WIDTH/2-.011), 0, height/2), bevel=.002)
        cube(root, f'Smooth inner end {sign}', (WIDTH-.018, .0045, height),
             (0, sign*(DEPTH/2-.011), height/2), bevel=.002)
        cube(root, f'Continuous rim long {sign}', (.013, DEPTH, .008),
             (sign*(WIDTH/2-.0065), 0, height-.004), bevel=.003)
        cube(root, f'Continuous rim short {sign}', (WIDTH-.026, .013, .008),
             (0, sign*(DEPTH/2-.0065), height-.004), bevel=.003)
        for y in [-.235, -.115, 0, .115, .235]:
            cube(root, f'External stiffening rib {sign} {y}', (.007, .008, height-.016),
                 (sign*(WIDTH/2-.004), y, (height-.016)/2+.004), collision=False, bevel=.002)
        # Closed external shell-grip recess. It never protrudes into the cavity.
        grip_z = height*.62
        cube(root, f'External recessed grip {sign}', (.085, .0015, .022),
             (0, sign*(DEPTH/2-.001), grip_z), material='dark', collision=False, bevel=.002)
        for x in [-.046, .046]:
            cube(root, f'Grip molded edge {sign} {x}', (.009, .006, .032),
                 (x, sign*(DEPTH/2-.003), grip_z), collision=False, bevel=.002)
        cube(root, f'Grip upper arch {sign}', (.10, .006, .008),
             (0, sign*(DEPTH/2-.003), grip_z+.014), collision=False, bevel=.003)
        cube(root, f'External label holder {sign}', (.071, .002, .022),
             (-.105, sign*(DEPTH/2-.001), height*.36), collision=False, bevel=.002)
        cube(root, f'Label card {sign}', (.061, .001, .014),
             (-.105, sign*(DEPTH/2-.0002), height*.36), material='paper', collision=False, bevel=.001)
    for x in [-1, 1]:
        for y in [-1, 1]:
            cube(root, f'Outer rounded corner post {x} {y}', (.012, .012, height-.008),
                 (x*(WIDTH/2-.006), y*(DEPTH/2-.006), (height-.008)/2), collision=False, bevel=.004)
    return root


def clone_tree(source, name):
    copies = {}
    for old in [source, *source.children_recursive]:
        new = tag(old.copy())
        if old.data:
            new.data = old.data.copy()
        scene.collection.objects.link(new)
        copies[old] = new
    for old, new in copies.items():
        new.parent = copies.get(old.parent)
        new.matrix_basis = old.matrix_basis.copy()
        new.name = name+'__'+old.name
        if old.get('sim_body'):
            bid = name if old == source else str(old.get('task_instance')).replace('F05', name)
            new['task_instance'] = bid
            new['hb_body_id'] = bid
    root = copies[source]
    root.name = name
    root.location = (0, 0, 0)
    root.rotation_mode = 'XYZ'
    root.rotation_euler = (0, 0, 0)
    root.scale = (1, 1, 1)
    return root


def mesh_object(root, name, vertices, faces, visual=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    mesh.update()
    ob = tag(bpy.data.objects.new(name, mesh))
    scene.collection.objects.link(ob)
    ob.parent = root
    if visual:
        mesh.materials.append(materials['aluminum' if root.get('cad_object_number') in [11, 20] else 'steel'])
        ob['hb_no_collision'] = True
        for polygon in mesh.polygons:
            polygon.use_smooth = False
    else:
        ob['hb_collision_type'] = 'mesh'
        ob['hb_collision_only'] = True
        ob.hide_render = True
        ob.display_type = 'WIRE'
    return ob


def bounds(root):
    bpy.context.view_layer.update()
    pts = [c.matrix_world@Vector(v) for c in root.children_recursive
           if c.type == 'MESH' and not c.get('hb_collision_only') for v in c.bound_box]
    return (Vector(tuple(min(v[i] for v in pts) for i in range(3))),
            Vector(tuple(max(v[i] for v in pts) for i in range(3))))


def floor_at(root, x, y, z):
    lo, hi = bounds(root)
    root.location += Vector((x-(lo.x+hi.x)/2, y-(lo.y+hi.y)/2, z-lo.z))


# The receiving vehicle is an exact geometry clone of the original F05.
cart = clone_tree(objects['F05'], 'F32_cart')
cart.location = CART_POSITION
cart['mass'] = 7.
cart['asset_id'] = 'original_cart_single_shared_receiving_tray'
for child in cart.children_recursive:
    if child.get('sim_body') and '_wheel_' in str(child.get('task_instance', '')):
        child['frictionloss'] = .02 if 'swivel' in str(child.get('task_instance')) else .08
        child['damping'] = .005
shared_depth = .065
# Derive the mounting surface from the actual original cart's upper platform.
# The previous hard-coded .797 m placed the box above the .680 m deck.
bpy.context.view_layer.update()
deck = max((c for c in cart.children if c.type == 'MESH' and 'Powder coated platform' in c.name),
           key=lambda c: max((cart.matrix_world.inverted()@c.matrix_world@Vector(v)).z for v in c.bound_box))
deck_top_local = max((cart.matrix_world.inverted()@deck.matrix_world@Vector(v)).z for v in deck.bound_box)
shared = tray('F32_bin', (-.08, 0, deck_top_local), shared_depth, parent=cart)
shared['shared_receiving_bin'] = True
target_bounds = json.loads(shared['bin_inner_bounds'])
resets, goals, spawns = [dict(old_fields[k]) for k in
                         ['hb_task40_resets', 'hb_task40_goals', 'hb_task40_robot_spawns']]
for values in [resets, goals, spawns]:
    for number in range(11, 17):
        values.pop(f'I{number:02d}', None)
stations = []
for typ in range(1, 7):
    count = 12 if typ == 4 else 6
    task = f'I{typ+7:02d}' if typ >= 4 else None
    y = .85+(typ-1)*.38
    cad_number = {4: 8, 5: 11, 6: 20}.get(typ)
    model_body = {1: 'F13', 2: 'F14', 3: 'F15'}.get(typ)
    flat_thickness = [0, .0864, .0476, .068][typ] if typ <= 3 else cad_objects[cad_number]['flat_thickness_m']
    source = tray(f'F31_bin_{typ}', (SOURCE_X, y, SOURCE_Z), 2*flat_thickness)
    source['part_type'] = typ
    ids, positions = [], {}
    for n in range(count):
        bid = f'F31_part_{typ}_{n}'
        if model_body:
            root = clone_tree(objects[model_body], bid)
            if typ == 3:
                root.rotation_euler.x = math.pi/2
            root['source_model_body'] = model_body
            root['asset_id'] = ['thick_pipe', 'thin_pipe', 'irregular_part'][typ-1]
        else:
            data = cad_objects[cad_number]
            root = empty(bid, mass=data['mass_kg'])
            root['sim_joint'] = 'free'
            root['asset_id'] = 'ipd_'+data['name']
            root['cad_object_number'] = cad_number
            root['source_file'] = data['source_file']
            root['source_sha256'] = data['source_sha256']
            root['cad_uniform_scale'] = data['uniform_scale']
            mesh_object(root, bid+'__Original IPD CAD surface', data['vertices'], data['faces'], visual=True)
            for j, hull in enumerate(data['convex_hulls']):
                mesh_object(root, bid+f'__CoACD convex {j:03d}', hull['vertices'], hull['faces'])
        root['part_type'] = typ
        root['flat_thickness_m'] = flat_thickness
        root['single_layer'] = True
        root['hb_friction'] = (1.05, .01, .0005)
        if typ == 3:
            dx, dy = [-.19, 0, .19][n//2], [-.09, .09][n % 2]
        elif typ == 4:
            dx, dy = [-.20, -.067, .067, .20][n//3], [-.112, 0, .112][n % 3]
        else:
            dx, dy = [-.15, .15][n//3], [-.112, 0, .112][n % 3]
        floor_at(root, SOURCE_X+dx, y+dy, SOURCE_Z+BASE+.0005)
        lo, hi = bounds(root)
        measured = float(hi.z-lo.z)
        assert abs(measured-flat_thickness) < .00005, (bid, measured, flat_thickness)
        root['grasp'] = (0, 0, flat_thickness/2)
        ids.append(bid)
        positions[bid] = {'position': list(root.location), 'quaternion': list(root.rotation_euler.to_quaternion())}
    spawn = {'xy': [7.92, y], 'yaw': 0.,
             'operation_side': 'west edge of shallow parts tray; front-row candidate 0', 'validated': False}
    if task:
        resets[task] = positions
        goals[task] = {'placement': {'F32_bin': target_bounds}}
        spawns[task] = spawn
    record = {'task': task, 'type': typ, 'shape': root['asset_id'],
              'source': source['task_instance'], 'pieces': ids, 'source_count': count,
              'source_position': list(source.location), 'target': 'F32_bin', 'cart': 'F32_cart',
              'spawn': spawn, 'default_candidate': ids[0], 'source_model_body': model_body,
              'model_source': cad_objects[cad_number]['source_file'] if cad_number else 'existing original factory '+model_body,
              'model_number': cad_number, 'uniform_scale': cad_objects[cad_number]['uniform_scale'] if cad_number else 1.,
              'flat_thickness_m': flat_thickness, 'bin_effective_depth_m': 2*flat_thickness,
              'bin_depth_to_thickness_ratio': 2.,
              'bin_outer_dimensions_m': [DEPTH, WIDTH, BASE+2*flat_thickness],
              'bin_outer_local_dimensions_m': [WIDTH, DEPTH, BASE+2*flat_thickness],
              'bin_inner_bounds': json.loads(source['bin_inner_bounds']),
              'single_flat_layer': True}
    stations.append(record)

for field, values in [('hb_task40_resets', resets), ('hb_task40_goals', goals), ('hb_task40_robot_spawns', spawns)]:
    for key, value in old_fields[field].items():
        if key not in {f'I{i:02d}' for i in range(11, 17)}:
            assert values[key] == value
    scene[field] = json.dumps(values)
for field in ['hb_layout_overrides', 'hb_task40_joint_resets']:
    values = old_fields[field]
    for number in range(11, 17):
        values.pop(f'I{number:02d}', None)
    scene[field] = json.dumps(values)
exclusions = [pair for pair in json.loads(scene.get('hb_contact_exclusions', '[]'))
              if not any(str(value).startswith('F32_') for value in pair)]
exclusions.extend([[str(v).replace('F05', 'F32_cart') for v in pair]
                   for pair in list(exclusions) if any(str(v).startswith('F05') for v in pair)])
scene['hb_contact_exclusions'] = json.dumps(exclusions)
scene['hb_factory_six_part_types'] = json.dumps(stations)
scene['hb_factory_sort_task_mapping'] = json.dumps({'I11': 4, 'I12': 5, 'I13': 6})
scene['hb_factory_shared_receiving_bin'] = 'F32_bin'
scene['hb_factory_real_industrial_cad'] = json.dumps(cad_index)
scene[TAG] = True
scene.pop('hb_factory_deep_original_bins_20261121', None)
scene.pop('hb_factory_deep_bin_lineage', None)
blue = materials['blue'].node_tree.nodes.get('Principled BSDF')
report = {'scene': 'factory', 'active_recipe': str(Path(__file__).relative_to(ROOT)),
          'cad_index': 'asset_library/factory_ipd_parts/index.json',
          'cad_provenance': 'source/external/ipd/provenance.json',
          'bin_reference': 'Utz RAKO shallow Euro containers; benchmark original blue 600x370 adaptation',
          'bin_reference_url': shared['bin_style_reference_url'],
          'original_blue_material': {'base_color_linear_rgba': list(blue.inputs['Base Color'].default_value),
                                     'metallic': float(blue.inputs['Metallic'].default_value),
                                     'roughness': float(blue.inputs['Roughness'].default_value)},
          'tray_material': {'name': pp.name, 'base_color_matches_original_blue': True,
                            'metallic': 0., 'roughness': .4, 'material': 'polypropylene'},
          'stations': stations, 'tasks': [s for s in stations if s['task']],
          'source_parts_total': sum(s['source_count'] for s in stations),
          'accepted_candidate_total': sum(s['source_count'] for s in stations if s['task']),
          'shared_target': {'body': 'F32_bin', 'cart': 'F32_cart',
                            'cart_position': list(cart.location), 'bin_local_position': list(shared.location),
                            **target_bounds, 'effective_depth_m': shared_depth,
                            'outer_height_m': BASE+shared_depth, 'mounted_on_actual_cart_deck': True,
                            'cart_original_dimensions_m': [1., .65], 'only_one_receiving_cart_and_bin': True},
          'original_I01_I10_presets_unchanged': True}
bpy.context.view_layer.update()
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.wm.save_as_mainfile(filepath=str(SOURCE))
report['source_sha256'] = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
(OUT/'authoring.json').write_text(json.dumps(report, indent=2))
print('FACTORY_WIDE_REAL_PARTS_AUTHORED', json.dumps({'source_parts': report['source_parts_total'],
      'candidates': report['accepted_candidate_total'], 'shared_target': target_bounds}), flush=True)
