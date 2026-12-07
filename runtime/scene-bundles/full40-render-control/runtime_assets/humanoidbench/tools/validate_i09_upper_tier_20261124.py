"""Validate F05's 10 cm upper-tier change and a passive I09 cargo drop.

The drop is an isolated asset/support check using the real F05, F12 and three
I09 parts. It is not robot grasping, carrying, pushing, or task completion.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse
import copy
import hashlib
import json
import os
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from humanoidbench.execution.geometry import Geometry
from humanoidbench.tasks import spec

TOL = 3e-6
UPPER = [f"factory_c{i}" for i in range(222, 227)]
COLUMNS = [f"factory_c{i}" for i in (230, 234, 238, 242)]


def vector(node, key):
    return np.fromstring(node.get(key, ""), sep=" ")


def same_attributes(before, after, skip=()):
    assert before.tag == after.tag
    assert set(before.attrib) - set(skip) == set(after.attrib) - set(skip)
    for key, value in before.attrib.items():
        if key in skip:
            continue
        try:
            a, b = np.array(value.split(), float), np.array(after.get(key).split(), float)
        except ValueError:
            assert value == after.get(key), (before.tag, before.get("name"), key)
        else:
            assert a.shape == b.shape and np.allclose(a, b, atol=TOL, rtol=0), (
                before.get("name"), key, a.tolist(), b.tolist())


def same_tree(before, after):
    same_attributes(before, after)
    assert len(before) == len(after)
    for a, b in zip(before, after):
        same_tree(a, b)


def xml_check(old_path, new_path):
    old = ET.parse(old_path).getroot().find("worldbody/body[@name='F05']")
    new = ET.parse(new_path).getroot().find("worldbody/body[@name='F05']")
    assert old is not None and new is not None
    same_attributes(old, new)
    prior = {n.get("name"): n for n in old.findall("geom")}
    current = {n.get("name"): n for n in new.findall("geom")}
    assert set(prior) == set(current)
    changed = []
    unchanged = []
    for name, before in prior.items():
        after = current[name]
        if name in UPPER:
            same_attributes(before, after, ("pos",))
            delta = vector(after, "pos") - vector(before, "pos")
            assert np.allclose(delta, [0, 0, -.1], atol=TOL, rtol=0), (name, delta)
            changed.append({"geom": name, "translation_m": delta.tolist()})
        elif name in COLUMNS:
            same_attributes(before, after, ("pos", "size"))
            assert np.allclose(vector(after, "pos") - vector(before, "pos"),
                               [0, 0, -.05], atol=TOL, rtol=0)
            assert np.allclose(vector(after, "size") - vector(before, "size"),
                               [0, 0, -.05], atol=TOL, rtol=0)
            lo = vector(after, "pos")[2] - vector(after, "size")[2]
            hi = vector(after, "pos")[2] + vector(after, "size")[2]
            assert abs(lo - .2) < TOL and abs(hi - .58) < TOL, (name, lo, hi)
            changed.append({"geom": name, "bottom_m": float(lo), "top_m": float(hi)})
        else:
            same_attributes(before, after)
            unchanged.append(name)
    assert abs(vector(current["factory_c217"], "pos")[2] +
               vector(current["factory_c217"], "size")[2] - .2) < TOL
    assert abs(vector(current["factory_c222"], "pos")[2] +
               vector(current["factory_c222"], "size")[2] - .58) < TOL
    for name in ("F05_grasp",):
        a, b = old.find(f"site[@name='{name}']"), new.find(f"site[@name='{name}']")
        same_tree(a, b)
        assert abs(vector(b, "pos")[2] - .86) < TOL
    for before, after in zip(old.findall("body"), new.findall("body")):
        same_tree(before, after)
    assert len(old.findall("body")) == len(new.findall("body")) == 4
    return {"export": str(new_path.relative_to(ROOT)), "changed_colliders": changed,
            "unchanged_geom_attributes": unchanged, "wheel_subtrees_unchanged": True,
            "lower_deck_m": .2, "handle_center_m": .86}


def absolute_assets(root, path):
    compiler = root.find("compiler")
    for node in root.findall("asset/*"):
        filename = node.get("file")
        if not filename:
            continue
        directory = compiler.get("meshdir" if node.tag == "mesh" else "texturedir", "")
        candidate = (path.parent / directory / filename).resolve()
        if not candidate.exists():
            candidate = (ROOT / "scenes/factory" / directory / filename).resolve()
        assert candidate.exists(), candidate
        node.set("file", str(candidate))
    compiler.attrib.pop("meshdir", None)
    compiler.attrib.pop("texturedir", None)


def isolated_model(path, objects):
    root = ET.parse(path).getroot()
    absolute_assets(root, path)
    world = root.find("worldbody")
    keep = [copy.deepcopy(world.find(f"body[@name='{name}']")) for name in objects]
    architecture = world.find("body[@name='Architecture']")
    # This is the original floor under F05, not a substitute support surface.
    floor = copy.deepcopy(architecture.find("geom[@name='factory_c483']"))
    floor_inertial = copy.deepcopy(architecture.find("inertial"))
    assert floor is not None
    for node in list(world):
        if node.tag != "light":
            world.remove(node)
    architecture = ET.SubElement(world, "body", name="Architecture")
    architecture.append(floor_inertial)
    architecture.append(floor)
    visible_floor = copy.deepcopy(floor)
    visible_floor.set("name", "validation_floor_visual")
    visible_floor.set("group", "1")
    visible_floor.set("contype", "0")
    visible_floor.set("conaffinity", "0")
    visible_floor.set("rgba", ".64 .66 .67 1")
    architecture.append(visible_floor)
    world.extend(keep)
    for tag in ("equality", "actuator", "sensor", "keyframe", "tendon"):
        node = root.find(tag)
        if node is not None:
            root.remove(node)
    contact = root.find("contact")
    kept_bodies = {node.get("name") for node in world.iter("body")}
    if contact is not None:
        for node in list(contact):
            if not all(node.get(key, "") in kept_bodies for key in ("body1", "body2")):
                contact.remove(node)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def geometry(model, data, task):
    return Geometry(SimpleNamespace(model=model, data=data, task=task,
                                   catalog=json.loads((ROOT / "scenes/factory/interaction_catalog.json").read_text())))


def mesh_surface(model, data, height):
    body = model.body("F05").id
    triangles = []
    for geom in range(model.ngeom):
        if model.geom_bodyid[geom] != body or model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = model.geom_dataid[geom]
        start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
        vertices = model.mesh_vert[start:start + count]
        world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
        local = (world - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
        start, count = model.mesh_faceadr[mesh], model.mesh_facenum[mesh]
        tri = local[model.mesh_face[start:start + count]]
        mask = (np.ptp(tri[:, :, 2], axis=1) < 3e-5) & (np.abs(tri[:, :, 2].mean(1) - height) < 3e-5)
        triangles.extend(tri[mask])
    assert triangles, ("No horizontal visual mesh at height", height)
    triangles = np.asarray(triangles)
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                  triangles[:, 2] - triangles[:, 0]), axis=1).sum() / 2
    assert area > .5, (height, area)
    return {"local_height_m": height, "horizontal_mesh_area_m2": float(area),
            "horizontal_triangle_count": len(triangles),
            "local_min_m": triangles.reshape(-1, 3).min(0).tolist(),
            "local_max_m": triangles.reshape(-1, 3).max(0).tolist()}


def render(model, data, path, title):
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(camera)
    camera.lookat[:] = data.xpos[model.body("F05").id] + [0, 0, .42]
    camera.distance, camera.azimuth, camera.elevation = 2.0, 125, -22
    option = mujoco.MjvOption()
    option.geomgroup[:] = 1
    option.geomgroup[2] = option.geomgroup[5] = 0
    option.sitegroup[:] = 0
    with mujoco.Renderer(model, height=800, width=1000) as renderer:
        renderer.update_scene(data, camera=camera, scene_option=option)
        image = Image.fromarray(renderer.render().copy())
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, 32), fill=(245, 247, 249))
    draw.text((16, 10), title, fill=(20, 30, 40))
    image.save(path)


def free_pose(model, data, name, position, quaternion):
    body = model.body(name).id
    joint = model.body_jntadr[body]
    assert model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
    address = model.jnt_qposadr[joint]
    data.qpos[address:address + 3] = position
    data.qpos[address + 3:address + 7] = quaternion


def velocity(model, data, name):
    result = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, model.body(name).id, result, 0)
    return {"linear_m_s": float(np.linalg.norm(result[3:])),
            "angular_rad_s": float(np.linalg.norm(result[:3]))}


def support_contacts(model, data):
    rows = []
    for index, contact in enumerate(data.contact):
        bodies = [model.body(model.geom_bodyid[g]).name for g in (contact.geom1, contact.geom2)]
        if set(bodies) != {"F05", "F12"}:
            continue
        force = np.zeros(6)
        mujoco.mj_contactForce(model, data, index, force)
        rows.append({"bodies": bodies, "geoms": [model.geom(g).name for g in (contact.geom1, contact.geom2)],
                     "normal_force_n": float(force[0]), "penetration_m": max(0., float(-contact.dist)),
                     "position_m": contact.pos.tolist()})
    return rows


def drop_check(path, task, out):
    parts, basket, cart = task["objects"][:3], task["objects"][3], task["objects"][4]
    assert basket == "F12" and cart == "F05", task["objects"]
    model, data = isolated_model(path, [cart, basket] + parts)
    geom = geometry(model, data, task)
    body = model.body(cart).id
    origin, rotation = data.xpos[body].copy(), data.xmat[body].reshape(3, 3).copy()
    quaternion = data.xquat[body].copy()
    bottom = .58 + .03
    free_pose(model, data, basket, origin + rotation @ np.array([0, 0, bottom]), quaternion)
    mujoco.mj_forward(model, data)
    # Original parts fit in three rows in the original basket's clear interior.
    for part, y in zip(parts, [-.070, .015, .084]):
        free_pose(model, data, part, [0, 0, 0], [1, 0, 0, 0])
        mujoco.mj_forward(model, data)
        low, _ = geom.bounds(part)
        free_pose(model, data, part,
                  origin + rotation @ np.array([0, y, bottom + .012 + .003 - low[2]]), quaternion)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    assert min((float(c.dist) for c in data.contact), default=0.) > -.001
    initial = {name: data.xpos[model.body(name).id].tolist() for name in [cart, basket] + parts}
    samples = []
    steps = round(4.0 / model.opt.timestep)
    for step in range(steps):
        mujoco.mj_step(model, data)
        if (step + 1) % round(.1 / model.opt.timestep) == 0:
            contacts = support_contacts(model, data)
            samples.append({"time_s": float(data.time), "support_contact_count": len(contacts),
                            "support_normal_force_n": sum(c["normal_force_n"] for c in contacts),
                            "basket_position_m": data.xpos[model.body(basket).id].tolist(),
                            "basket_velocity": velocity(model, data, basket),
                            "cart_velocity": velocity(model, data, cart)})
    geom = geometry(model, data, task)
    upper_lo, upper_hi = geom.region(cart, "upper")
    basket_lo, basket_hi = geom.bounds(basket)
    contacts = support_contacts(model, data)
    assert contacts and all(any(g == "factory_c222" for g in row["geoms"]) for row in contacts), contacts
    assert abs(basket_lo[2] - upper_lo[2]) < .003, (basket_lo, upper_lo)
    assert np.all(basket_lo[:2] >= upper_lo[:2]) and np.all(basket_hi[:2] <= upper_hi[:2])
    last_second = [row for row in samples if row["time_s"] >= 3. - 1e-6]
    assert all(row["support_normal_force_n"] > 2.5 for row in last_second), last_second
    assert all(row["basket_velocity"]["linear_m_s"] < .02 and
               row["basket_velocity"]["angular_rad_s"] < .05 for row in last_second)
    assert all(row["cart_velocity"]["linear_m_s"] < .02 and
               row["cart_velocity"]["angular_rad_s"] < .05 for row in last_second)
    cart_drift = data.xpos[body] - initial[cart]
    # Passive swivel casters can move a little while the dropped load seats.
    # Require a stable final second and a bounded shift, without constraining
    # the original wheel joints or adding artificial damping.
    assert np.linalg.norm(cart_drift) < .05, cart_drift
    cargo = []
    basket_id = model.body(basket).id
    basket_origin, basket_rot = data.xpos[basket_id], data.xmat[basket_id].reshape(3, 3)
    for part in parts:
        low, high = geom.bounds(part)
        # Bodies remain inside basket bounds and above its base; support may
        # pass through another part, which is valid for a packed cargo load.
        assert np.all(low[:2] >= basket_lo[:2] - .002) and np.all(high[:2] <= basket_hi[:2] + .002)
        assert low[2] >= basket_lo[2] + .008 and high[2] < basket_hi[2] + .002
        assert velocity(model, data, part)["linear_m_s"] < .02
        cargo.append({"body": part, "bounds_min_m": low.tolist(), "bounds_max_m": high.tolist(),
                      "basket_local_position_m": ((data.xpos[model.body(part).id] - basket_origin) @ basket_rot).tolist(),
                      "velocity": velocity(model, data, part)})
    assert np.isfinite(data.qpos).all() and not any(w.number for w in data.warning)
    render(model, data, out / "i09_loaded_basket_settled.png",
           "I09 passive support check: F12 + F13/F14/F15 on F05 upper deck (0.58 m)")
    return {"all_passed": True, "scope": "4 s isolated passive free drop; original cart, wheel joints, basket, parts and floor contacts; no robot or external force",
            "drop_gap_m": .03, "duration_s": float(data.time), "initial_body_positions_m": initial,
            "cart_drift_m": cart_drift.tolist(), "basket_bottom_m": float(basket_lo[2]),
            "upper_region_min_m": upper_lo.tolist(), "upper_region_max_m": upper_hi.tolist(),
            "final_support_contacts": contacts, "stable_last_second": True, "cargo": cargo,
            "samples": samples, "mujoco_warnings": []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, default=ROOT / "artifacts/i09_upper_tier_20261124/before")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/i09_upper_tier_20261124")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    task = spec("factory", "I09")
    xmls = []
    for filename in ["scene.xml", "scene_g1.xml"]:
        old = args.before / "scenes/factory" / filename
        if not old.exists():
            old = args.before / filename
        xmls.append(xml_check(old, ROOT / "scenes/factory" / filename))
    model, data = isolated_model(ROOT / "scenes/factory/scene.xml", ["F05"])
    geom = geometry(model, data, task)
    low, high = geom.region("F05", "upper")
    cart_z = data.xpos[model.body("F05").id, 2]
    assert abs(low[2] - cart_z - .58) < TOL
    visual = {"upper": mesh_surface(model, data, .58), "lower": mesh_surface(model, data, .2),
              "placement_region_min_m": low.tolist(), "placement_region_max_m": high.tolist()}
    render(model, data, args.output / "i09_cart_overview.png",
           "I09 F05: upper deck 0.58 m | lower deck 0.20 m | handle 0.86 m")
    drop = drop_check(ROOT / "scenes/factory/scene.xml", task, args.output)
    source = ROOT / "source/blender_master/factory.blend"
    report = {"all_passed": True, "scope": __doc__.strip(), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "task": "I09", "task_objects": task["objects"], "before_backup": str(args.before),
              "xml_exports": xmls, "visual_mesh_and_placement": visual, "passive_loaded_basket_drop": drop,
              "previews": ["i09_cart_overview.png", "i09_loaded_basket_settled.png"]}
    destination = args.output / "validation.json"
    destination.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"all_passed": True, "upper_deck_m": .58, "loaded_basket_stable": True,
                      "source_sha256": report["source_sha256"], "report": str(destination)}))


if __name__ == "__main__":
    main()
