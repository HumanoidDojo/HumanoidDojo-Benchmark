"""Verify the apartment cloth profiles without SONIC, DDS, rendering or stepping."""

import inspect
import json
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from robocasa.environments.g1_reference_apartment_scene import G1ReferenceApartmentScene
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import Arena


EXPECTED_ACTIVE = {
    "A02": [],
    "A03": [],
    "A05": [],
}
VERTICES = {}


def configure(task, profile):
    # Exercise the real constructor's metadata and selection without creating
    # a robot/controller. Compile its runtime scene independently below.
    with patch.object(ManipulationEnv, "__init__", return_value=None):
        env = G1ReferenceApartmentScene(task_id=task, cloth_physics=profile)
    arena = Arena(str(env.scene_path))
    original = ET.tostring(arena.root)
    env._configure_cloth_physics(arena.root)
    compiled = mujoco.MjModel.from_xml_string(arena.get_xml())
    if profile == "full":
        assert ET.tostring(arena.root) == original
    else:
        # Pinning is the only XML mutation: topology, materials, collision
        # parameters, masses, solver and all other scene content stay intact.
        for flex in arena.root.iter("flexcomp"):
            pins = list(flex.findall("pin"))
            if flex.get("name") in env.cloth_physics_profile["fixed_cloth"]:
                assert len(pins) == 1
                assert list(map(int, pins[0].get("id").split())) == list(
                    range(VERTICES[flex.get("name")])
                )
                flex.remove(pins[0])
            else:
                assert not pins
        assert ET.tostring(arena.root) == original
    return env, compiled


def flex_positions(model):
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    mujoco.mj_flex(model, data)
    return data.flexvert_xpos.copy()


def main():
    assert inspect.signature(G1ReferenceApartmentScene).parameters["cloth_physics"].default == "full"
    assert inspect.signature(G1ReferenceApartmentScene).parameters["task_id"].default == "A05"
    for removed in ("A01", "A04"):
        try:
            configure(removed, "task")
        except ValueError as exc:
            assert "disabled" in str(exc)
        else:
            raise AssertionError(f"Removed task accepted: {removed}")
    env, source = configure("A05", "full")
    assert env.cloth_physics_profile["active_cloth"] == list(VERTICES)
    assert env.cloth_physics_profile["fixed_cloth"] == []
    initial_flex = flex_positions(source)
    assert source.nflex == 0 and source.nflexvert == 0
    rigid_nv = source.nv - 3 * sum(VERTICES.values())
    results = []
    for task, active in EXPECTED_ACTIVE.items():
        env, model = configure(task, "task")
        profile = env.cloth_physics_profile
        assert profile["active_cloth"] == active
        assert profile["fixed_cloth"] == [name for name in VERTICES if name not in active]
        assert env.scene_provenance["cloth_physics"] == profile
        assert model.nv == rigid_nv + 3 * sum(VERTICES[name] for name in active)
        np.testing.assert_allclose(flex_positions(model), initial_flex, atol=1e-12, rtol=0)
        for attribute in ("flex_elem", "flex_edge", "flex_texcoord", "flex_radius",
                          "flex_contype", "flex_conaffinity", "flex_condim", "flex_friction",
                          "flex_solref", "flex_solimp", "flex_margin", "flex_matid"):
            np.testing.assert_array_equal(getattr(model, attribute), getattr(source, attribute))
        for flex in range(model.nflex):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, flex)
            start, count = model.flex_vertadr[flex], model.flex_vertnum[flex]
            body_ids = model.flex_vertbodyid[start:start + count]
            assert bool(np.all(body_ids == 0)) == (name not in active)
        assert model.opt.solver == source.opt.solver and model.opt.iterations == source.opt.iterations
        assert model.opt.timestep == source.opt.timestep
        results.append({"task": task, "nv": model.nv, **profile})
    print(json.dumps({"status": "passed", "source_nv": source.nv,
                      "full_profile_default_preserved": True, "tasks": results}, indent=2))


if __name__ == "__main__":
    main()
