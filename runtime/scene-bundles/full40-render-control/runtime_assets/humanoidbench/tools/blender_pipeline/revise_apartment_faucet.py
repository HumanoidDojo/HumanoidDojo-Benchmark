"""Author an isolated kitchen-faucet candidate without changing the source file.

Run with the repository's .blender-venv Python. Only the two disconnected old
faucet components, their explicit colliders, and newly created faucet objects
and materials may change. The default output is a reversible candidate.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Matrix, Vector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    root_dir = args.root.resolve()
    out_dir = root_dir / 'artifacts/apartment_faucet_20261117'
    source = (args.source or root_dir / 'source/blender_master/reference_apartment.blend').resolve()
    output = (args.output or out_dir / 'candidate.blend').resolve()
    report_path = (args.report or out_dir / 'geometry_change.json').resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False, use_scripts=False)
    scene = bpy.context.scene
    assert not scene.get('hb_kitchen_faucet_revision'), 'Candidate input must contain the original faucet.'
    owner = bpy.data.objects['HB_kitchen_sink']
    shared = bpy.data.objects['reference_apartment_details_visual_50']
    old_materials = set(bpy.data.materials.keys())
    new_names = set()
    owner_props = dict(owner.items())
    original_seed = json.loads(owner['hb_seed'])
    original_collisions_meta = json.loads(owner['hb_collisions'])

    def serial(value):
        if isinstance(value, (str, int, float, bool, type(None))):
            return value
        try:
            return [serial(v) for v in value]
        except TypeError:
            return str(value)

    def fingerprint():
        h = hashlib.sha256()
        for obj in sorted(scene.objects, key=lambda obj: obj.name):
            if obj.name in new_names or obj == shared:
                continue
            h.update(obj.name.encode())
            h.update(json.dumps([list(row) for row in obj.matrix_world]).encode())
            props = {key: serial(val) for key, val in obj.items()}
            if obj == owner:
                props = {key: val for key, val in props.items() if key not in ('hb_seed', 'hb_collisions')}
            h.update(json.dumps(props, sort_keys=True).encode())
            if obj.type == 'MESH':
                coords = np.empty(len(obj.data.vertices) * 3, dtype=np.float32)
                obj.data.vertices.foreach_get('co', coords)
                h.update(coords.tobytes())
                for face in obj.data.polygons:
                    h.update(str((tuple(face.vertices), face.material_index, face.use_smooth)).encode())
                for layer in obj.data.uv_layers:
                    uv = np.empty(len(layer.data) * 2, dtype=np.float32)
                    layer.data.foreach_get('uv', uv)
                    h.update(uv.tobytes())
                h.update(str([mat.name if mat else None for mat in obj.data.materials]).encode())
        for name in sorted(old_materials):
            mat = bpy.data.materials[name]
            h.update(str((name, tuple(mat.diffuse_color), mat.metallic, mat.roughness, mat.use_nodes)).encode())
            if mat.use_nodes:
                for node in mat.node_tree.nodes:
                    h.update(str((node.name, node.type, [(sock.name, serial(sock.default_value)) for sock in node.inputs if hasattr(sock, 'default_value')], node.image.name if node.type == 'TEX_IMAGE' and node.image else None)).encode())
                h.update(str([(link.from_node.name, link.from_socket.name, link.to_node.name, link.to_socket.name) for link in mat.node_tree.links]).encode())
        for image in sorted(bpy.data.images, key=lambda image: image.name):
            h.update(str((image.name, image.filepath, tuple(image.size), image.colorspace_settings.name)).encode())
            if image.packed_file:
                h.update(image.packed_file.data)
        h.update(str((scene.render.engine, scene.view_settings.view_transform, scene.view_settings.look, scene.view_settings.exposure, scene.view_settings.gamma)).encode())
        h.update(json.dumps({key: serial(val) for key, val in scene.items() if key != 'hb_kitchen_faucet_revision'}, sort_keys=True).encode())
        return h.hexdigest()

    before = fingerprint()
    adjacency = [set() for _ in shared.data.vertices]
    for edge in shared.data.edges:
        i, j = edge.vertices
        adjacency[i].add(j)
        adjacency[j].add(i)
    remaining = set(range(len(shared.data.vertices)))
    components = []
    sink_local = owner.matrix_world.inverted() @ shared.matrix_world
    while remaining:
        todo = [remaining.pop()]
        indices = []
        while todo:
            idx = todo.pop()
            indices.append(idx)
            for adj in adjacency[idx]:
                if adj in remaining:
                    remaining.remove(adj)
                    todo.append(adj)
        points = [sink_local @ shared.data.vertices[idx].co for idx in indices]
        components.append(dict(indices=indices, vertex_count=len(indices), bounds=[[min(point[k] for point in points) for k in range(3)], [max(point[k] for point in points) for k in range(3)]]))
    removed = [part for part in components if part['bounds'][0][2] > 0.94 and part['bounds'][1][2] > 1.29]
    assert len(removed) == 2 and all(part['vertex_count'] == 256 for part in removed)
    cut = {idx for part in removed for idx in part['indices']}

    def retained_faces(mesh, omit):
        records = []
        for face in mesh.polygons:
            if set(face.vertices) & omit:
                assert set(face.vertices) <= omit, 'Old faucet must be disconnected from the basin.'
                continue
            corners = []
            for idx, loop_idx in zip(face.vertices, face.loop_indices):
                corners.append((tuple(mesh.vertices[idx].co), tuple(tuple(layer.data[loop_idx].uv) for layer in mesh.uv_layers)))
            # Canonical cyclic start preserves exact coordinates, UVs, winding.
            corners = min(tuple(corners[i:] + corners[:i]) for i in range(len(corners)))
            records.append((corners, face.material_index, face.use_smooth))
        return sorted(records)

    basin_before = retained_faces(shared.data, cut)
    basin_hash = hashlib.sha256(repr(basin_before).encode()).hexdigest()
    # BMesh may discard an all-false sharp_edge layer. Preserve that layer and
    # its values explicitly, including the original schema used for auditing.
    original_edge_sharp = None
    if shared.data.attributes.get('sharp_edge') is not None:
        attr = shared.data.attributes['sharp_edge']
        original_edge_sharp = {}
        for edge in shared.data.edges:
            if not set(edge.vertices) & cut:
                key = tuple(sorted(tuple(shared.data.vertices[idx].co) for idx in edge.vertices))
                original_edge_sharp[key] = attr.data[edge.index].value
    bm = bmesh.new()
    bm.from_mesh(shared.data)
    bm.verts.ensure_lookup_table()
    bmesh.ops.delete(bm, geom=[bm.verts[idx] for idx in cut], context='VERTS')
    bm.to_mesh(shared.data)
    bm.free()
    shared.data.update()
    if original_edge_sharp is not None:
        attr = shared.data.attributes.get('sharp_edge') or shared.data.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE')
        for edge in shared.data.edges:
            key = tuple(sorted(tuple(shared.data.vertices[idx].co) for idx in edge.vertices))
            attr.data[edge.index].value = original_edge_sharp[key]
    assert len(shared.data.vertices) == 480
    assert retained_faces(shared.data, set()) == basin_before, 'Basin geometry, UV, or shading changed.'

    def material(name, color, roughness, metallic):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        mat.diffuse_color = (*color, 1)
        mat.metallic = metallic
        mat.roughness = roughness
        shader = mat.node_tree.nodes['Principled BSDF']
        shader.inputs['Base Color'].default_value = (*color, 1)
        shader.inputs['Metallic'].default_value = metallic
        shader.inputs['Roughness'].default_value = roughness
        return mat

    satin = material('Apartment faucet brushed stainless', (0.56, 0.59, 0.61), 0.245, 1.0)
    polished = material('Apartment faucet machined stainless', (0.59, 0.62, 0.64), 0.205, 1.0)
    dark = material('Apartment faucet outlet and gasket', (0.022, 0.025, 0.027), 0.38, 0.22)
    mesh_material = material('Apartment faucet aerator screen steel', (0.26, 0.29, 0.30), 0.27, 1.0)
    materials = [satin, polished, dark, mesh_material]
    objects = []

    def mesh_object(name, vertices, faces, mat, smooth=True):
        name = 'ApartmentFaucet_' + name
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(vertices, [], faces)
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.parent = owner
        obj.matrix_parent_inverse = Matrix.Identity(4)
        obj.location = (0, 0, 0)
        obj['hb_no_collision'] = True
        obj['hb_faucet_component'] = name[len('ApartmentFaucet_'):]
        mesh.materials.append(mat)
        for face in mesh.polygons:
            face.use_smooth = smooth
        new_names.add(name)
        objects.append(obj)
        return obj

    def lathe(name, center, profile, mat, axis=(0, 0, 1), sides=64, closed=False, ellipse=(1, 1)):
        axis = Vector(axis).normalized()
        u = Vector((1, 0, 0))
        if abs(axis.dot(u)) > 0.9:
            u = Vector((0, 1, 0))
        u = (u - axis * u.dot(axis)).normalized()
        v = axis.cross(u).normalized()
        center = Vector(center)
        vertices, faces = [], []
        for height, radius in profile:
            for j in range(sides):
                theta = math.tau * j / sides
                vertices.append(tuple(center + height * axis + radius * (math.cos(theta) * ellipse[0] * u + math.sin(theta) * ellipse[1] * v)))
        n = len(profile) if closed else len(profile) - 1
        for k in range(n):
            next_k = (k + 1) % len(profile)
            for j in range(sides):
                a, b = k * sides + j, k * sides + (j + 1) % sides
                faces.append((a, b, next_k * sides + (j + 1) % sides, next_k * sides + j))
        if not closed:
            faces.append(tuple(range(sides - 1, -1, -1)))
            faces.append(tuple((len(profile) - 1) * sides + j for j in range(sides)))
        return mesh_object(name, vertices, faces, mat)

    def tube(name, points, radius, mat, sides=48):
        points = [Vector(point) for point in points]
        vertices, faces = [], []
        for i, point in enumerate(points):
            tangent = points[min(i + 1, len(points) - 1)] - points[max(i - 1, 0)]
            tangent.normalize()
            u = Vector((1, 0, 0))
            if abs(tangent.dot(u)) > 0.95:
                u = Vector((0, 1, 0))
            u = (u - tangent * u.dot(tangent)).normalized()
            v = tangent.cross(u).normalized()
            for j in range(sides):
                theta = math.tau * j / sides
                vertices.append(tuple(point + radius * (math.cos(theta) * u + math.sin(theta) * v)))
        for k in range(len(points) - 1):
            for j in range(sides):
                a, b = k * sides + j, k * sides + (j + 1) % sides
                faces.append((a, b, b + sides, a + sides))
        faces.append(tuple(range(sides - 1, -1, -1)))
        faces.append(tuple((len(points) - 1) * sides + j for j in range(sides)))
        return mesh_object(name, vertices, faces, mat)

    # The old back edge is only 25 mm deep. An elliptical escutcheon hugs that
    # steel lip instead of adding a new countertop or a floating wide round pad.
    mount_y = 0.1308
    lathe('MountGasket', (0, mount_y, 0), [(0.9995, .034), (1.002, .034)], dark, ellipse=(1, .335))
    lathe('MountingEscutcheon', (0, mount_y, 0), [(1.002, .033), (1.003, .037), (1.007, .037), (1.009, .032)], polished, ellipse=(1, .335))
    lathe('TaperedMixerBody', (0, mount_y, 0), [(1.007, .011), (1.012, .011), (1.017, .019), (1.022, .020), (1.085, .0188), (1.103, .0175), (1.108, .0155)], satin)
    lathe('LowerBodyCollar', (0, mount_y, 0), [(1.020, .0202), (1.021, .0207), (1.024, .0207), (1.025, .0200)], polished)
    lathe('SwivelCollar', (0, mount_y, 0), [(1.098, .0179), (1.100, .0185), (1.109, .0185), (1.111, .0162)], polished)
    lathe('SwivelSeal', (0, mount_y, 0), [(1.110, .0145), (1.111, .0145)], dark)

    end_y, spring_z = -.0596, 1.292
    radius_y = (mount_y - end_y) / 2
    center_y = (mount_y + end_y) / 2
    path = [(0, mount_y, 1.107 + (spring_z - 1.107) * j / 12) for j in range(13)]
    path += [(0, center_y + radius_y * math.cos(math.pi * j / 72), spring_z + .065 * math.sin(math.pi * j / 72)) for j in range(1, 73)]
    tube('ContinuousGooseneckSpout', path, .0125, satin)
    # Hollow collar, actual recessed outlet and fine intersecting screen wires.
    lathe('AeratorHousing', (0, end_y, 0), [(1.266, .0142), (1.2675, .0153), (1.289, .0153), (1.292, .0139), (1.292, .0118), (1.2685, .0118), (1.266, .0122)], polished, closed=True)
    lathe('AeratorRecess', (0, end_y, 0), [(1.2696, .0117), (1.2701, .0117)], dark)
    screen_vertices, screen_faces = [], []
    screen_radius, spacing, wire = .0109, .0021, .00018
    # Eight-sided wire meshes remain legible at close range and avoid an opaque
    # painted disk masquerading as the entire aerator.
    for axis in (0, 1):
        for k in range(-5, 6):
            offset = k * spacing
            extent = math.sqrt(max(0, screen_radius ** 2 - offset ** 2))
            if extent <= .001:
                continue
            start = len(screen_vertices)
            for along in (-extent, extent):
                for j in range(8):
                    theta = math.tau * j / 8
                    p = [along, offset + wire * math.cos(theta), 1.2689 + wire * math.sin(theta)]
                    if axis:
                        p[0], p[1] = p[1], p[0]
                    p[1] += end_y
                    screen_vertices.append(tuple(p))
            for j in range(8):
                screen_faces.append((start + j, start + (j + 1) % 8, start + 8 + (j + 1) % 8, start + 8 + j))
    mesh_object('AeratorScreen', screen_vertices, screen_faces, mesh_material)
    lathe('LeverPivot', (0, mount_y, 1.073), [(.014, .0115), (.022, .0125), (.031, .0125), (.033, .0105)], polished, axis=(1, 0, 0))
    lathe('LeverPivotSeal', (0, mount_y, 1.073), [(.031, .0108), (.032, .0108)], dark, axis=(1, 0, 0))
    lever_start = Vector((.032, mount_y, 1.073))
    lever_end = Vector((.053, mount_y - .024, 1.136))
    lever_axis = (lever_end - lever_start).normalized()
    length = (lever_end - lever_start).length
    lathe('SingleLever', lever_start, [(0, .0057), (.003, .0067), (length - .004, .0067), (length - .001, .0058), (length, .0035)], satin, axis=lever_axis, sides=48)

    def collider(name, kind, position, size, direction=(0, 0, 1)):
        return dict(name='kitchen_sink_faucet_' + name, type=kind, pos=list(position), size=list(size), quat=list(Vector((0, 0, 1)).rotation_difference(Vector(direction).normalized())), rgba=[.5, .5, .5, 1], friction=[1.1, .01, .0005])

    # More detailed render mesh, deliberately simpler explicit contact surface.
    collisions = [
        collider('mount', 'box', (0, mount_y, 1.005), (.037, .0124, .005)),
        collider('mount_neck', 'cylinder', (0, mount_y, 1.0115), (.011, .0065, 0)),
        collider('mixer', 'cylinder', (0, mount_y, 1.062), (.020, .044, 0)),
        collider('aerator', 'cylinder', (0, end_y, 1.279), (.0153, .013, 0)),
    ]
    collision_path = [(0, mount_y, 1.11), (0, mount_y, spring_z)]
    collision_path += [(0, center_y + radius_y * math.cos(math.pi * j / 16), spring_z + .065 * math.sin(math.pi * j / 16)) for j in range(1, 17)]
    for idx, (start, end) in enumerate(zip(collision_path[:-1], collision_path[1:])):
        start, end = Vector(start), Vector(end)
        collisions.append(collider(f'spout_{idx:02d}', 'capsule', (start + end) / 2, (.0125, (end - start).length / 2, 0), end - start))
    collisions += [collider('lever_pivot', 'cylinder', (.0235, mount_y, 1.073), (.0125, .0095, 0), (1, 0, 0)), collider('lever', 'capsule', (lever_start + lever_end) / 2, (.0067, length / 2, 0), lever_axis)]
    old_collision_names = {'kitchen_sink_faucet_collision', 'kitchen_sink_spout_collision'}
    kept_collisions = [row for row in original_seed['collisions'] if row['name'] not in old_collision_names]
    assert len(original_seed['collisions']) - len(kept_collisions) == 2
    new_seed = dict(original_seed, collisions=kept_collisions + collisions)
    owner['hb_seed'] = json.dumps(new_seed)
    # Preserve pre-existing convenience metadata entries byte-for-value, although
    # their legacy friction differs from the authoritative original hb_seed.
    kept_meta = [row for row in original_collisions_meta if row['name'] not in old_collision_names]
    owner['hb_collisions'] = json.dumps(kept_meta + collisions)
    assert {key: val for key, val in new_seed.items() if key != 'collisions'} == {key: val for key, val in original_seed.items() if key != 'collisions'}
    assert fingerprint() == before, 'Unrelated scene, object, material, image, or task metadata changed.'
    scene['hb_kitchen_faucet_revision'] = 'gooseneck_20261117'
    bpy.context.view_layer.update()
    new_bounds = []
    for obj in objects:
        points = [vertex.co for vertex in obj.data.vertices]
        new_bounds.append(dict(name=obj.name, vertices=len(obj.data.vertices), faces=len(obj.data.polygons), material=obj.data.materials[0].name, bounds_sink_local=[[min(point[k] for point in points) for k in range(3)], [max(point[k] for point in points) for k in range(3)]]))
    report = dict(
        source=str(source), source_sha256=source_hash, candidate=str(output),
        revision='gooseneck_20261117', owner=owner.name, shared_mesh=shared.name,
        removed_components=removed, preserved_basin_vertex_count=480,
        preserved_basin_face_count=len(basin_before), preserved_basin_sha256=basin_hash,
        preserved_basin_sharp_edge_attribute=original_edge_sharp is not None,
        unrelated_appearance_sha256=before, unrelated_appearance_unchanged=True,
        physical_body_mass_inertia_joints_sites_unchanged=True,
        original_mount_xy_m=[0, .1512], mount_xy_m=[0, mount_y],
        mount_shift_m=[0, mount_y - .1512, 0],
        outlet_bottom_sink_local_m=[0, end_y, 1.266],
        original_outlet_lower_surface_m=[0, -.0596, 1.266],
        tube_radius_m=.0125, spout_top_m=spring_z + .065 + .0125,
        new_objects=new_bounds,
        new_materials=[dict(name=mat.name, roughness=mat.roughness, metallic=mat.metallic, base_color=list(mat.diffuse_color), texture_dependencies=[]) for mat in materials],
        removed_collision_names=sorted(old_collision_names), new_collisions=collisions,
        notes=[
            'Only the two disconnected original L-tube components are removed from the shared basin mesh.',
            'Mount center shifts 20.4 mm toward the basin onto the existing 25 mm rear steel lip; no sink or cabinet moves.',
            'Continuous high-arc mesh replaces disconnected right-angle tubes; outlet lower plane and forward position retained.',
            'Mesh-only geometry and scalar Principled PBR support both MuJoCo and USD export.',
            'Fine per-component roughness variation is explicit .205/.245/.27, without procedural or image dependencies.',
            'Decorative fixed lever adds no joints, controls, sites or water simulation.',
            'Library bathroom faucet was inspected for anatomy; kitchen-sized continuous arc is authored to retain this scene outlet target.',
        ],
    )
    # Keep original texture path strings, including when the parent applies the
    # exact same transformation to the canonical path after candidate review.
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output), relative_remap=False)
    report['candidate_sha256'] = hashlib.sha256(output.read_bytes()).hexdigest()
    if source != output:
        assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash
    report_path.write_text(json.dumps(report, indent=2))
    print(json.dumps({key: val for key, val in report.items() if key not in ('removed_components', 'new_collisions', 'new_objects')}, indent=2), flush=True)


if __name__ == '__main__':
    main()
