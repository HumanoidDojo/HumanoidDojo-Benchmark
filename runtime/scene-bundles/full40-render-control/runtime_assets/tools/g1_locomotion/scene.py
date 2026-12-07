"""Build a free-root G1 scene from the installed RoboCasa kitchen assets."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .controller import ASSETS


def build_scene(kitchen=True, layout=1, style=1, seed=0):
    robot = ET.parse(ASSETS / "g1_29dof.xml").getroot()
    home = np.fromstring(robot.find(".//key").get("qpos"), sep=" ")
    home_joints = [j.get("name") for j in robot.findall(".//worldbody//joint")]
    for mesh in robot.findall(".//mesh[@file]"):
        mesh.set("file", str(ASSETS / "meshes" / mesh.get("file")))
    if not kitchen:
        robot.find("compiler").attrib.pop("meshdir", None)
        model = mujoco.MjModel.from_xml_string(ET.tostring(robot, encoding="unicode"))
        model.opt.timestep = 0.002
        data = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, data, 0)
        mujoco.mj_forward(model, data)
        return model, data, "", {"scene": "flat", "spawn": home[:3].tolist()}

    import robosuite
    import robocasa  # register kitchen environments
    from robosuite.controllers import load_composite_controller_config
    from robosuite.utils.mjcf_utils import add_prefix

    env = robosuite.make(
        env_name="Kitchen", robots="G1FloatingBody",
        controller_configs=load_composite_controller_config(robot="G1FloatingBody"),
        layout_ids=layout, style_ids=style, seed=seed,
        has_renderer=False, has_offscreen_renderer=False,
        use_camera_obs=False, initialization_noise=None,
    )
    try:
        env.reset()
        scene = ET.fromstring(env.sim.model.get_xml())
        saved_joints = {name: env.sim.data.get_joint_qpos(name).copy()
                        if isinstance(env.sim.data.get_joint_qpos(name), np.ndarray)
                        else float(env.sim.data.get_joint_qpos(name))
                        for name in env.sim.model.joint_names}
        spawn = np.array(env.init_robot_base_pos, dtype=float)
        yaw = float(env.init_robot_base_ori_anchor[2])
        walls = [fixture.name for fixture in env.fixtures.values()
                 if getattr(fixture, "enclosing_wall", False)]
    finally:
        env.close()

    old_prefixes = ("robot0_", "gripper0_", "mobilebase0_", "mount0_")
    worldbody = scene.find("worldbody")
    for child in list(worldbody):
        if child.get("name", "").startswith(old_prefixes):
            worldbody.remove(child)
    for tag in ("actuator", "sensor", "contact", "equality", "tendon"):
        element = scene.find(tag)
        if element is not None:
            for child in list(element):
                if any(value.startswith(old_prefixes) for sub in child.iter() for value in sub.attrib.values()):
                    element.remove(child)
    for element in list(scene.findall("keyframe")):
        scene.remove(element)

    # Bake AMO's joint defaults before merging into the kitchen's defaults.
    defaults = robot.find("default/joint").attrib
    for joint in robot.findall(".//worldbody//joint"):
        for name, value in defaults.items():
            joint.attrib.setdefault(name, value)
    add_prefix(robot, prefix="g1_")
    body = robot.find("worldbody/body")
    body.set("pos", "0 0 1")
    worldbody.append(body)
    for tag in ("asset", "actuator", "sensor", "contact", "equality"):
        destination = scene.find(tag)
        if destination is None:
            destination = ET.SubElement(scene, tag)
        for element in robot.findall(tag):
            for child in element:
                # Keep the kitchen's ground, textures and lighting.
                if tag == "asset" and child.tag != "mesh":
                    continue
                destination.append(child)
    option = scene.find("option")
    option.set("timestep", "0.002")
    option.set("iterations", "50")
    option.set("solver", "PGS")
    # Locomotion is simulated in this exported scene; the RoboCasa task wrapper
    # does not step it or interpret its high-level velocity/height commands.
    model = mujoco.MjModel.from_xml_string(ET.tostring(scene, encoding="unicode"))
    data = mujoco.MjData(model)
    for name, value in saved_joints.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            continue
        adr = model.jnt_qposadr[jid]
        if np.ndim(value):
            data.qpos[adr:adr + len(value)] = value
        else:
            data.qpos[adr] = value
    for name, value in zip(home_joints, home[7:]):
        data.qpos[model.jnt_qposadr[model.joint("g1_" + name).id]] = value
    free_adr = model.jnt_qposadr[model.joint("g1_pelvis").id]
    # Start a little farther into the aisle than the manipulation pose.
    spawn[:2] -= 0.35 * np.array([np.cos(yaw), np.sin(yaw)])
    spawn[2] = 1.0
    data.qpos[free_adr:free_adr + 3] = spawn
    data.qpos[free_adr + 3:free_adr + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(model, data)
    metadata = {"scene": "robocasa_kitchen", "layout": layout, "style": style,
                "seed": seed, "spawn": spawn.tolist(), "yaw": yaw, "walls": walls}
    return model, data, "g1_", metadata
