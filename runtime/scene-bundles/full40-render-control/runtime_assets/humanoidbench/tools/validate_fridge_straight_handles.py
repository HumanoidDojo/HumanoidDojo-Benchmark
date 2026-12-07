"""Validate the apartment's straight pulls, 4 mm center seam and engine exports.

The previous curved-pull check remains separate. This check compares the saved
Blender authority with a pre-edit backup, then reads both physics/render exports.
No scene asset is written; only --output is created.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np


SCENE = "reference_apartment"
DOORS = ("fridge_door_0", "fridge_door_1")
MARKER = "FRIDGE_SOURCE_SNAPSHOT="
GEOMETRY_TOLERANCE = 2e-6
PENETRATION_TOLERANCE = 0.002


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def blender_snapshot(blend, root, edge_names):
    """Called in a separate Blender-Python process; inspect without saving."""
    import bpy

    bpy.ops.wm.open_mainfile(filepath=str(blend), load_ui=False, use_scripts=False)
    scene = bpy.context.scene

    def value(item):
        if item is None or isinstance(item, (str, bool, int, float)):
            return item
        if isinstance(item, bpy.types.ID):
            return item.name
        try:
            return [value(x) for x in item]
        except TypeError:
            return str(item)

    def properties(item):
        fields = {}
        for prop in item.bl_rna.properties:
            if prop.identifier == "rna_type" or prop.is_readonly or prop.type not in (
                    "BOOLEAN", "INT", "FLOAT", "STRING", "ENUM", "POINTER"):
                continue
            try:
                current = getattr(item, prop.identifier)
                if prop.type != "POINTER" or current is None or isinstance(current, bpy.types.ID):
                    fields[prop.identifier] = value(current)
            except (AttributeError, TypeError, ValueError):
                pass
        return fields

    def node_tree(tree):
        if tree is None:
            return None
        return {
            "nodes": [{"properties": properties(node),
                       "inputs": {socket.identifier: value(socket.default_value)
                                  for socket in node.inputs if hasattr(socket, "default_value")},
                       "color_ramp": properties(node.color_ramp) if hasattr(node, "color_ramp") else None,
                       "ramp_elements": [(element.position, list(element.color))
                                         for element in node.color_ramp.elements]
                       if hasattr(node, "color_ramp") else None}
                      for node in sorted(tree.nodes, key=lambda node: node.name)],
            "links": sorted((link.from_node.name, link.from_socket.identifier,
                             link.to_node.name, link.to_socket.identifier) for link in tree.links),
        }

    materials = {material.name: {"properties": properties(material),
                                "nodes": node_tree(material.node_tree)}
                 for material in bpy.data.materials}
    images = {}
    for image in bpy.data.images:
        if image.type in ("RENDER_RESULT", "COMPOSITING"):
            continue
        packed = [hashlib.sha256(item.packed_file.data).hexdigest()
                  for item in image.packed_files]
        candidates = [Path(bpy.path.abspath(image.filepath))]
        if image.filepath.startswith("//"):
            candidates.append(root / "source/blender_master" / image.filepath[2:])
        if packed:
            content = sorted(packed)
        else:
            found = next((path for path in candidates if path.is_file()), None)
            content = [sha(found)] if found else []
        images[image.name] = {"content_sha256": content, "size": list(image.size),
                              "source": image.source, "alpha_mode": image.alpha_mode,
                              "colorspace": image.colorspace_settings.name}

    objects, edges, handles, material_users = {}, {}, {}, {}
    for obj in sorted(scene.objects, key=lambda obj: obj.name):
        owner = obj
        while owner is not None and not owner.get("sim_body"):
            owner = owner.parent
        owner_id = owner.get("task_instance", owner.name) if owner else None
        is_handle = owner_id in DOORS and "pull" in obj.name.lower()
        record = {"type": obj.type, "parent": obj.parent.name if obj.parent else None,
                  "matrix_world": [list(row) for row in obj.matrix_world],
                  "hide_render": obj.hide_render, "hide_viewport": obj.hide_viewport,
                  "modifiers": [properties(modifier) for modifier in obj.modifiers],
                  "constraints": [properties(constraint) for constraint in obj.constraints]}
        if obj.type == "MESH":
            mesh = obj.data
            for material in mesh.materials:
                if material:
                    material_users.setdefault(material.name, []).append(obj.name)
            vertices = [list(vertex.co) for vertex in mesh.vertices]
            surface = {"polygons": [(list(face.vertices), face.material_index, face.use_smooth)
                                     for face in mesh.polygons],
                       "materials": [material.name if material else None for material in mesh.materials],
                       "uv_layers": {layer.name: [list(item.uv) for item in layer.data]
                                     for layer in mesh.uv_layers},
                       "active_uv": mesh.uv_layers.active.name if mesh.uv_layers.active else None}
            record["surface_sha256"] = canonical_hash(surface)
            record["vertices_sha256"] = canonical_hash(vertices)
            if obj.name in edge_names or is_handle:
                frame = owner.matrix_world.inverted() @ obj.matrix_world
                points = [list(frame @ vertex.co) for vertex in mesh.vertices]
                if obj.name in edge_names:
                    edges[obj.name] = {"door": owner_id, "vertices_door_local": points,
                                       "surface_sha256": record["surface_sha256"],
                                       "matrix_world": record["matrix_world"]}
                if is_handle:
                    handles[obj.name] = {"door": owner_id,
                                         "bounds_door_local": [np.min(points, axis=0).tolist(),
                                                               np.max(points, axis=0).tolist()]}
        elif obj.type == "LIGHT":
            record["light"] = {"properties": properties(obj.data),
                                "nodes": node_tree(obj.data.node_tree)}
        if not is_handle and obj.name not in edge_names:
            objects[obj.name] = canonical_hash(record)
    settings = {"render": properties(scene.render), "view": properties(scene.view_settings),
                "display": properties(scene.display_settings), "compositor": node_tree(scene.node_tree),
                "world": {"properties": properties(scene.world), "nodes": node_tree(scene.world.node_tree)}
                if scene.world else None}
    return {"objects": objects, "edge_meshes": edges, "handles": handles,
            "materials_sha256": canonical_hash(materials),
            "materials": {name: canonical_hash(record) for name, record in materials.items()},
            "material_users": material_users,
            "images_sha256": canonical_hash(images), "images": images,
            "scene_settings_sha256": canonical_hash(settings)}


def source_snapshot(root, blend, edge_names):
    command = [str(root / ".blender-venv/bin/python"), str(Path(__file__).resolve()),
               "--inspect-blend", str(blend), "--root", str(root),
               "--edge-names", json.dumps(edge_names)]
    result = subprocess.run(command, check=True, capture_output=True, text=True, cwd=root)
    line = next((line for line in result.stdout.splitlines() if line.startswith(MARKER)), None)
    if line is None:
        raise ValueError(f"Blender snapshot did not return JSON: {result.stdout[-1000:]}")
    return json.loads(line[len(MARKER):])


def inspect_source(validator, baseline, author_path):
    author = json.loads(author_path.read_text())
    validator.report["author_report"] = {"file": str(author_path), "sha256": sha(author_path)}
    validator.check("author: requested 20 mm to 4 mm seam revision",
                    abs(author["target_gap_m"] - .004) < 1e-9
                    and abs(author["original_gap_m"] - .020) < 1e-9)
    signature = author.get("unchanged_appearance_sha256", "")
    validator.check("author: unchanged-appearance fingerprint recorded",
                    isinstance(signature, str) and len(signature) == 64
                    and author.get("unrelated_appearance_unchanged") is True,
                    unchanged_appearance_sha256=signature)
    edge_records = author["edge_meshes"]
    validator.check("author: two door changes recorded", len(author["door_changes"]) == 2)
    names = [record["name"] for record in edge_records]
    before = source_snapshot(validator.root, baseline / "source/blender_master/reference_apartment.blend", names)
    after = source_snapshot(validator.root, validator.root / "source/blender_master/reference_apartment.blend", names)
    existing_material_changes = sorted(name for name in before["materials"]
                                       if before["materials"][name] != after["materials"].get(name))
    added_materials = sorted(after["materials"].keys() - before["materials"].keys())
    material_name = author["new_handle_material"]
    allowed_users = set(after["handles"])
    validator.check("source: every existing material unchanged; one pull-only material added",
                    not existing_material_changes and added_materials == [material_name]
                    and set(after["material_users"].get(material_name, [])) <= allowed_users,
                    existing_material_count=len(before["materials"]),
                    changed_existing_materials=existing_material_changes,
                    added_materials=added_materials,
                    new_material_users=after["material_users"].get(material_name, []))
    for field in ("images_sha256", "scene_settings_sha256"):
        validator.check(f"source: baseline {field} unchanged", before[field] == after[field],
                        baseline=before[field], current=after[field])
    changed = sorted(name for name in before["objects"].keys() | after["objects"].keys()
                     if before["objects"].get(name) != after["objects"].get(name))
    validator.check("source: all objects outside seam meshes and pulls unchanged",
                    not changed, compared_object_count=len(before["objects"]), changed_objects=changed)
    edge_results = []
    for record in edge_records:
        name = record["name"]
        old, new = before["edge_meshes"][name], after["edge_meshes"][name]
        vertices_before = np.asarray(old["vertices_door_local"])
        vertices_after = np.asarray(new["vertices_door_local"])
        displacement = np.asarray(record["displacement_door_local"], dtype=float)
        indices = np.asarray(record["moved_vertex_indices"], dtype=int)
        expected = vertices_before.copy()
        expected[indices] += displacement
        error = float(np.max(np.abs(vertices_after - expected)))
        actual_moved = np.flatnonzero(np.max(np.abs(vertices_after - vertices_before), axis=1)
                                     > GEOMETRY_TOLERANCE)
        side = 1 if old["door"] == DOORS[0] else -1
        passed = (len(indices) > 0 and np.array_equal(np.sort(indices), actual_moved)
                  and np.allclose(displacement, [side * .008, 0, 0], atol=1e-9, rtol=0)
                  and error < GEOMETRY_TOLERANCE
                  and old["surface_sha256"] == new["surface_sha256"]
                  and old["matrix_world"] == new["matrix_world"])
        result = {"name": name, "door": old["door"], "moved_vertices": len(indices),
                  "max_vertex_error_m": error, "passed": passed}
        edge_results.append(result)
        validator.check(f"source: {name} only inner seam vertices extend 8 mm", passed, **{
            key: value for key, value in result.items() if key not in ("name", "passed")})
    validator.report["source_appearance_comparison"] = {
        "baseline_blend_sha256": sha(baseline / "source/blender_master/reference_apartment.blend"),
        "current_blend_sha256": sha(validator.root / "source/blender_master/reference_apartment.blend"),
        "edge_meshes": edge_results, "current_handle_visuals": after["handles"],
        "image_count": len(after["images"]), "non_seam_non_handle_objects": len(after["objects"])}
    for door in DOORS:
        handles = [record for record in after["handles"].values() if record["door"] == door]
        low = np.min([record["bounds_door_local"][0] for record in handles], axis=0)
        high = np.max([record["bounds_door_local"][1] for record in handles], axis=0)
        x = .35 if door == DOORS[0] else -.35
        validator.check(f"source: {door} straight-pull visual bounds",
                        abs(high[2] - low[2] - .7) < GEOMETRY_TOLERANCE
                        and np.max(np.abs((low + high)[[0, 2]] / 2 - [x, .93])) < GEOMETRY_TOLERANCE
                        and abs(low[1] - (-.109)) < GEOMETRY_TOLERANCE,
                        bounds_door_local=[low.tolist(), high.tolist()])


def load_baseline_model(root, baseline):
    """Resolve content-addressed asset files against the original repository."""
    source = root / "scenes" / SCENE / "scene.xml"
    document = ET.parse(baseline / "scenes" / SCENE / "scene.xml").getroot()
    compiler = document.find("compiler")
    for asset in document.findall("asset/*"):
        if "file" not in asset.attrib:
            continue
        directory = compiler.get("meshdir" if asset.tag == "mesh" else "texturedir", "") if compiler is not None else ""
        asset.set("file", str((source.parent / directory / asset.get("file")).resolve()))
    if compiler is not None:
        compiler.attrib.pop("meshdir", None)
        compiler.attrib.pop("texturedir", None)
    return mujoco.MjModel.from_xml_string(ET.tostring(document, encoding="unicode"))


def compare_baseline_exports(validator, baseline, current):
    before = json.loads((baseline / "isaac_assets" / SCENE / "authoring_manifest.json").read_text())
    old_bodies = {body["id"]: body for body in before["bodies"]}
    new_bodies = {body["id"]: body for body in current["manifest"]["bodies"]}
    changed_poses = [name for name in old_bodies.keys() | new_bodies.keys()
                     if name not in old_bodies or name not in new_bodies
                     or old_bodies[name]["world_matrix"] != new_bodies[name]["world_matrix"]]
    validator.check("baseline: every authored body pose and hinge location retained",
                    not changed_poses, changed_bodies=sorted(changed_poses))
    for field in ("bindings", "resets", "joint_resets", "robot_spawns", "layout_overrides", "goals"):
        old = json.loads((baseline / "scenes" / SCENE / "task40_authoring.json").read_text())
        new = json.loads((validator.root / "scenes" / SCENE / "task40_authoring.json").read_text())
        validator.check(f"baseline: task {field} unchanged", old.get(field) == new.get(field))
    baseline_model = load_baseline_model(validator.root, baseline)
    model = current["model"]
    changed_materials = []
    for index in range(baseline_model.nmat):
        name = baseline_model.material(index).name
        mid = model.material(name).id
        if any(not np.array_equal(getattr(baseline_model, field)[index], getattr(model, field)[mid])
               for field in ("mat_rgba", "mat_specular", "mat_shininess", "mat_roughness")):
            changed_materials.append(name)
    old_material_names = {baseline_model.material(index).name for index in range(baseline_model.nmat)}
    new_material_names = {model.material(index).name for index in range(model.nmat)}
    added_materials = sorted(new_material_names - old_material_names)
    author = json.loads(Path(validator.report["author_report"]["file"]).read_text())
    expected_material = SCENE + "_" + author["new_handle_material"].replace(" ", "_")
    validator.check("baseline: existing exported material parameters unchanged",
                    added_materials == [expected_material] and not changed_materials,
                    material_count=model.nmat, changed_materials=changed_materials)
    old_textures = {path.name: sha(path) for path in (baseline / "isaac_assets" / SCENE / "textures").iterdir()
                    if path.is_file()}
    new_textures = {path.name: sha(path) for path in (validator.root / "isaac_assets" / SCENE / "textures").iterdir()
                    if path.is_file()}
    changed_textures = sorted(name for name in old_textures.keys() | new_textures.keys()
                              if old_textures.get(name) != new_textures.get(name))
    validator.check("baseline: exported texture files unchanged", not changed_textures,
                    texture_count=len(new_textures), changed_textures=changed_textures)
    return baseline_model


def handle_and_seam_geometry(validator, model, data):
    moving = []
    seam_points, outer_points = [], []
    for side, door in enumerate(DOORS):
        sign = 1 if side == 0 else -1
        x = sign * .35
        bid = model.body(door).id
        expected = {f"{door}_straight_pull": (mujoco.mjtGeom.mjGEOM_CAPSULE, [x, -.095, .93], [.014, .336]),
                    **{f"{door}_straight_mount_{j}": (mujoco.mjtGeom.mjGEOM_CYLINDER, [x, -.05625, z], [.011, .03875])
                       for j, z in enumerate((.68, 1.18))},
                    **{f"{door}_straight_collar_{j}": (mujoco.mjtGeom.mjGEOM_CYLINDER, [x, -.0205, z], [.0175, .003])
                       for j, z in enumerate((.68, 1.18))}}
        # Collar names are intentionally not used for discovery: the author
        # may call these base collars while their geometry remains unambiguous.
        gids = [int(gid) for gid in np.flatnonzero((model.geom_bodyid == bid) & (model.geom_group == 2))]
        for name, (kind, position, size) in expected.items():
            candidates = [gid for gid in gids if model.geom(gid).name == name]
            if not candidates and "collar" in name:
                candidates = [gid for gid in gids if model.geom_type[gid] == kind
                              and np.max(np.abs(model.geom_pos[gid] - position)) < GEOMETRY_TOLERANCE
                              and np.max(np.abs(model.geom_size[gid, :2] - size)) < GEOMETRY_TOLERANCE]
            if len(candidates) != 1:
                validator.check(f"geometry: {name} exists", False, candidates=len(candidates))
                continue
            gid = candidates[0]
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, model.geom_quat[gid])
            axis = rotation.reshape(3, 3)[:, 2]
            expected_axis = [0, 0, 1] if "straight_pull" in name else [0, 1, 0]
            passed = (model.geom_type[gid] == kind
                      and np.max(np.abs(model.geom_pos[gid] - position)) < GEOMETRY_TOLERANCE
                      and np.max(np.abs(model.geom_size[gid, :2] - size)) < GEOMETRY_TOLERANCE
                      and abs(np.dot(axis, expected_axis)) > 1 - 1e-8)
            validator.check(f"geometry: {name} position, radius, length and axis", passed,
                            actual_name=model.geom(gid).name, position=model.geom_pos[gid].tolist(),
                            radius_m=float(model.geom_size[gid, 0]),
                            half_length_m=float(model.geom_size[gid, 1]), axis=axis.tolist())
        panel = model.geom(f"fridge_panel_{side}_collision").id
        position, size = model.geom_pos[panel], model.geom_size[panel]
        validator.check(f"geometry: {door} panel widens only at center edge",
                        np.max(np.abs(position - [sign * .2165, 0, .955])) < GEOMETRY_TOLERANCE
                        and np.max(np.abs(size - [.2165, .0175, .955])) < GEOMETRY_TOLERANCE,
                        local_position=position.tolist(), half_size=size.tolist())
        local_inner = position + [sign * size[0], 0, 0]
        local_outer = position - [sign * size[0], 0, 0]
        rotation = data.xmat[bid].reshape(3, 3)
        seam_points.append(data.xpos[bid] + rotation @ local_inner)
        outer_points.append(data.xpos[bid] + rotation @ local_outer)
        moving.extend(gids)
        site = model.site(f"fridge_handle_{side}_site").id
        validator.check(f"geometry: {door} handle site centered on straight rail",
                        np.max(np.abs(model.site_pos[site] - [x, -.095, .93])) < GEOMETRY_TOLERANCE,
                        local_position=model.site_pos[site].tolist())
    gap = float(np.linalg.norm(seam_points[1] - seam_points[0]))
    validator.check("geometry: actual closed central panel gap is 4 mm",
                    abs(gap - .004) < GEOMETRY_TOLERANCE,
                    gap_m=gap, inner_edge_world= [point.tolist() for point in seam_points],
                    outer_edge_world=[point.tolist() for point in outer_points])
    return moving


def sweep(validator, model, data, moving, baseline_model):
    collision_ids = [int(gid) for gid in np.flatnonzero(model.geom_group == 2)]
    pairs = [(first, second) for first in moving for second in collision_ids
             if model.geom_bodyid[first] != model.geom_bodyid[second]
             and (second not in moving or first < second)]
    qids = [int(model.jnt_qposadr[model.joint(door + "_joint").id]) for door in DOORS]
    bqids = [int(baseline_model.jnt_qposadr[baseline_model.joint(door + "_joint").id]) for door in DOORS]
    baseline_data = mujoco.MjData(baseline_model)
    old_geoms = {baseline_model.geom(gid).name: gid for gid in range(baseline_model.ngeom)
                 if baseline_model.geom(gid).name}
    violations, sampled = {}, []
    for pattern in ("left_only", "right_only", "both"):
        for index, angle in enumerate(np.linspace(0, 88, 45)):
            angles = np.deg2rad([angle if pattern in ("left_only", "both") else 0,
                                angle if pattern in ("right_only", "both") else 0])
            mujoco.mj_resetData(model, data)
            data.qpos[qids] = angles
            mujoco.mj_forward(model, data)
            mujoco.mj_resetData(baseline_model, baseline_data)
            baseline_data.qpos[bqids] = angles
            mujoco.mj_forward(baseline_model, baseline_data)
            minimum, pair_min = .05, None
            for first, second in pairs:
                distance = float(mujoco.mj_geomDistance(model, data, first, second, .05, None))
                if not np.isfinite(distance):
                    raise ValueError("Non-finite direct geometry distance")
                if distance < minimum:
                    minimum, pair_min = distance, [model.geom(first).name, model.geom(second).name]
                if distance < -PENETRATION_TOLERANCE:
                    key = (first, second)
                    if key in violations and distance >= violations[key]["minimum_distance_m"]:
                        continue
                    names = [model.geom(first).name, model.geom(second).name]
                    old_distance = None
                    if all(name in old_geoms for name in names):
                        old_distance = float(mujoco.mj_geomDistance(
                            baseline_model, baseline_data, *[old_geoms[name] for name in names], .05, None))
                    violations[key] = {"geoms": names,
                                       "bodies": [model.body(int(model.geom_bodyid[gid])).name
                                                  for gid in (first, second)],
                                       "minimum_distance_m": distance,
                                       "baseline_same_named_pair_distance_m": old_distance,
                                       "joint_angles_deg": np.degrees(angles).tolist(),
                                       "pattern": pattern, "sample": index}
            sampled.append({"pattern": pattern, "sample": index,
                            "angles_deg": np.degrees(angles).tolist(),
                            "minimum_distance_m_capped_at_0_05": minimum, "closest_geoms": pair_min})
    failures = sorted(violations.values(), key=lambda row: row["minimum_distance_m"])
    result = {"sampled_poses": len(sampled), "samples_per_pattern": 45, "angle_range_deg": [0, 88],
              "moving_geometry_count": len(moving), "moving_geoms": [model.geom(gid).name for gid in moving],
              "pairs_per_pose": len(pairs), "direct_geometry_queries": len(pairs) * len(sampled),
              "includes_both_door_panels_and_parent_fridge": True,
              "collision_masks_and_contact_excludes_ignored": True,
              "only_exclusion": "Same-body shapes; duplicate unordered door pairs",
              "distance_query_cap_m": .05, "allowed_penetration_m": PENETRATION_TOLERANCE,
              "minimum_distance_m_capped_at_0_05": min(row["minimum_distance_m_capped_at_0_05"] for row in sampled),
              "violating_pairs": failures, "poses": sampled}
    validator.report["door_assembly_sweep"] = result
    validator.check("sweep: both complete doors vs every other-body collider", not failures,
                    sampled_poses=len(sampled), violating_pair_count=len(failures),
                    minimum_distance_m_capped_at_0_05=result["minimum_distance_m_capped_at_0_05"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--author-report", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--inspect-blend", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--edge-names", default="[]", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.inspect_blend:
        print(MARKER + json.dumps(blender_snapshot(args.inspect_blend.resolve(), root,
                                                  json.loads(args.edge_names)), allow_nan=False))
        return 0
    global mujoco
    import mujoco
    from validate_fridge_handles import Validation
    artifact = root / "artifacts/fridge_handles_straight_20261117"
    baseline = (args.baseline or artifact / "backup").resolve()
    author = (args.author_report or artifact / "authoring_changes.json").resolve()
    output = (args.output or artifact / "geometry_validation.json").resolve()
    sys.path.insert(0, str(root))
    from humanoidbench.env import ROOT
    if ROOT.resolve() != root:
        parser.error(f"Imported root {ROOT} differs from --root {root}")
    validator = Validation(root)
    validator.report.update(baseline=str(baseline), scope=(
        "Straight apartment pulls and 4 mm seam: source appearance preservation, native/MuJoCo "
        "geometry, 10 authored task resets, and 135 sampled complete-door clearance poses. "
        "No manipulation policy or continuous collision test."))
    current, baseline_model = None, None
    phases = [("saved Blender appearance comparison", lambda: inspect_source(validator, baseline, author))]
    for phase, action in phases:
        try:
            action()
        except Exception as exc:
            validator.capture_error(phase, exc)
    try:
        current = validator.exported_scene(SCENE)
        baseline_model = compare_baseline_exports(validator, baseline, current)
    except Exception as exc:
        validator.capture_error("exported and baseline geometry", exc)
    if current is not None:
        try:
            count = validator.task_resets(SCENE, current["row"])
            validator.check("10 apartment authored task resets checked", count == 10, task_count=count)
            validator.report["task_reset_count"] = count
        except Exception as exc:
            validator.capture_error("10 authored task reset mirrors", exc)
        try:
            moving = handle_and_seam_geometry(validator, current["model"], current["data"])
            if baseline_model is not None:
                sweep(validator, current["model"], current["data"], moving, baseline_model)
        except Exception as exc:
            validator.capture_error("straight handle/seam geometry and complete door sweep", exc)
    passed = not validator.report["errors"] and all(check["passed"] for check in validator.report["checks"])
    validator.report["status"] = "passed" if passed else "failed"
    validator.report["failed_checks"] = [check["name"] for check in validator.report["checks"] if not check["passed"]]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(validator.report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": validator.report["status"], "report": str(output),
                      "failed_checks": validator.report["failed_checks"],
                      "errors": [error["phase"] for error in validator.report["errors"]]}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
