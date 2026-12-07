"""Runtime smoke checks, not a robot task success benchmark."""
import json
import hashlib
import numpy as np
import mujoco
from .env import ROOT, SCENES, SceneEnv


def validate(steps=100):
    if steps < 1:
        raise ValueError("steps must be positive")
    results = []
    for key in SCENES:
        for robot in (False, True):
            result = {"scene": key, "robot": robot}
            try:
                with SceneEnv(key, robot=robot) as env:
                    m, d = env.model, env.data
                    for item in env.catalog["openable"]:
                        assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, item["joint"]) >= 0, item
                        if item.get("handle_site"):
                            assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, item["handle_site"]) >= 0, item
                    hand_count = sum("g1_" in (m.joint(j).name or "") and "_hand_" in (m.joint(j).name or "") for j in range(m.njnt))
                    if robot:
                        assert hand_count == 14, hand_count
                    # Passive robots can fall without a policy; test compilation/forward only.
                    if not robot:
                        env.step(nstep=steps)
                    finite = bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all())
                    warnings = {str(mujoco.mjtWarning(i)): int(w.number) for i,w in enumerate(d.warning) if w.number}
                    result.update(ok=finite and not warnings, finite=finite, warnings=warnings,
                                  steps=0 if robot else steps, bodies=m.nbody, joints=m.njnt,
                                  actuators=m.nu, dex3_joints=hand_count,
                                  sha256=hashlib.sha256(env.xml_path.read_bytes()).hexdigest())
            except Exception as exc:
                result.update(ok=False, error=str(exc))
            results.append(result)
            print(key, 'G1' if robot else 'environment', 'OK' if result['ok'] else result, flush=True)
    report = {"mujoco": mujoco.__version__, "models": results,
              "scope": "Environment finite stepping; robot compilation/forward only. No policy/task-success evaluation."}
    path = ROOT / "artifacts" / "validation.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if all(r['ok'] for r in results) else 1
