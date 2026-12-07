"""CPU checks for O03 magnetic damping, attachment scoring, and saved states."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(root, candidate=None):
    sys.path.insert(0, str(root))
    if candidate:
        sys.path.insert(0, str(candidate))
        MagneticBoard = load_module('candidate_magnet', candidate/'magnetic_board.py').MagneticBoard
        env_module = load_module('humanoidbench._candidate_env', candidate/'env.py')
        env_module.MagneticBoard = MagneticBoard
        env_module.ROOT = root
        SceneEnv = env_module.SceneEnv
    else:
        from humanoidbench.env import SceneEnv
        from humanoidbench.magnetic_board import MagneticBoard
    from check_g1_scoring_observer import toy, set_free, sample
    from g1_scoring_observer import SceneScoringObserver
    passed, trials = [], []

    # Genuine MuJoCo hand/eraser contacts establish acquisition away from the
    # board. Release precedes board contact; no phase result is injected.
    xml = '''<mujoco><option timestep=".002"/>
      <default><geom friction="1.1 .015 .002" condim="6"/></default>
      <worldbody>
       <body name="O05" pos="1 1 0"><geom type="box" pos="0 0 .5" size=".8 .02 .45" group="2"/></body>
       <body name="O14" pos="1 .6 .65"><joint type="free" damping=".003"/>
        <geom type="box" size=".06 .02 .015" group="2" mass=".06"/></body>
       <body name="g1_pelvis" pos="2 2 .8"/>
       <body name="g1_left_hand_palm_link" pos="2 2 1"><geom type="box" size=".04 .02 .015"/></body>
      </worldbody></mujoco>'''

    def fixture(acquire):
        e = toy(xml, 'O03', ['O14', 'O05'])
        e.magnet = MagneticBoard(e.model)
        observer = SceneScoringObserver(e).start()
        sample(observer, 0.)
        if acquire:
            set_free(e, 'O14', (1, .6, .8))
            hand = e.model.body('g1_left_hand_palm_link').id
            e.model.body_pos[hand] = [1, .5605, .8]
            mujoco.mj_forward(e.model, e.data)
            for tick in range(1, 6):
                result = sample(observer, tick*.05)
            assert result['phases']['O03-01']['complete'], result['phases']['O03-01']
            e.model.body_pos[hand] = [2, 2, 1]
        set_free(e, 'O14', (1, .9601, .8))
        return e, observer

    e, observer = fixture(True)
    peak_w = 0.
    for _ in range(850):
        e.magnet.apply(e.model, e.data)
        mujoco.mj_step(e.model, e.data)
        observer.capture_step()
        result = observer.observe()
        peak_w = max(peak_w, np.linalg.norm(e.data.qvel[3:6]))
    assert result['terminal'] and all(p['complete'] for p in result['phases'].values()), result['phases']
    assert result['phases']['O03-02']['evidence']['hand_sides'] == []
    assert result['phases']['O03-03']['evidence']['hold_seconds'] >= 1.
    passed.append('actual_hand_acquisition_then_released_attachment_completes_all_phases')

    e, observer = fixture(False)
    for _ in range(700):
        e.magnet.apply(e.model, e.data)
        mujoco.mj_step(e.model, e.data)
        observer.capture_step()
        result = observer.observe()
    assert not result['phases']['O03-01']['complete']
    assert not result['phases']['O03-02']['complete']
    passed.append('pre_attached_eraser_without_acquisition_does_not_complete_attachment')

    e, observer = fixture(True)
    for tick in range(1, 7):
        result = sample(observer, .25 + tick*.05)
    assert result['phases']['O03-02']['evidence']['board_contact']
    assert not result['phases']['O03-02']['complete'] and not result['terminal']
    passed.append('board_contact_without_magnetic_attraction_is_rejected')

    e, observer = fixture(True)
    e.magnet.apply(e.model, e.data)
    result = sample(observer, .30)
    assert not result['phases']['O03-02']['complete'], 'Brief touch credited as sustained attachment'
    hand = e.model.body('g1_left_hand_palm_link').id
    e.model.body_pos[hand] = [1.099, .9601, .8]
    mujoco.mj_forward(e.model, e.data)
    for tick in range(1, 25):
        e.magnet.apply(e.model, e.data)
        result = sample(observer, .30+tick*.05)
    assert result['phases']['O03-02']['complete'] and not result['terminal'], {
        'phases': result['phases'], 'terminal': result['terminal']}
    passed.append('held_magnetic_attachment_does_not_complete_release')

    # O10 still requires controlled contact for wiping; this change is O03-only.
    e.task['id'] = 'O10'
    observer = SceneScoringObserver(e).start()
    e.model.body_pos[hand] = [2, 2, 1]
    mujoco.mj_forward(e.model, e.data)
    sample(observer, float(e.data.time))
    ok, _ = observer._evaluate(observer.rules[1])
    assert not ok
    passed.append('O10_board_contact_still_requires_hand_contact')

    with SceneEnv('office', task='O03') as env:
        m, d, magnet = env.model, env.data, env.magnet
        eraser, board = magnet.eraser, magnet.board
        joint = int(m.body_jntadr[eraser])
        q, v = int(m.jnt_qposadr[joint]), int(m.jnt_dofadr[joint])
        rotation = d.xmat[board].reshape(3, 3).copy()
        normal = rotation @ np.array([0., -1., 0.])
        board_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == board and m.geom_group[g] == 2]
        offset = max(float((d.geom_xpos[g]-d.xpos[board])@normal)
                     + float(np.abs(d.geom_xmat[g].reshape(3, 3).T@normal)@m.geom_size[g])
                     for g in board_geoms if float(np.abs(d.geom_xmat[g].reshape(3, 3).T@rotation[:, 2])@m.geom_size[g]) > .2)
        plane = d.xpos[board] + normal*offset
        eraser_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == eraser and m.geom_group[g] == 2]

        def place(tilt=0., gap=.001):
            env.reset()
            r = rotation @ Rotation.from_euler('x', 90.+tilt, degrees=True).as_matrix()
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, r.reshape(-1))
            d.qpos[q:q+3] = plane + rotation[:, 2]*.6 + normal*.1
            d.qpos[q+3:q+7] = quat
            mujoco.mj_forward(m, d)
            measured = min(float((d.geom_xpos[g]-plane)@normal)
                           - float(np.abs(d.geom_xmat[g].reshape(3, 3).T@normal)@m.geom_size[g])
                           for g in eraser_geoms)
            d.qpos[q:q+3] += normal*(gap-measured)
            mujoco.mj_forward(m, d)

        for tilt in (0., 10., 30., 60., 90.):
            place(tilt)
            stable = best = 0.
            for _ in range(1500):
                env.step()
                vel = np.empty(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, eraser, vel, 0)
                touching = any({int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])} == {board, eraser}
                               for c in d.contact)
                good = touching and np.linalg.norm(vel[:3]) <= .25 and np.linalg.norm(vel[3:]) <= .08
                stable = stable+float(m.opt.timestep) if good else 0.
                best = max(best, stable)
            assert best >= 1., (tilt, best)
            assert not sum(d.warning.number), 'MuJoCo warning during settling'
            trials.append(dict(tilt_deg=tilt, stable_hold_s=best,
                               final_linear_mps=float(np.linalg.norm(vel[3:])),
                               final_angular_rps=float(np.linalg.norm(vel[:3]))))
        passed.append('real_eraser_settles_for_one_second_at_five_contact_angles')

        place()
        d.qvel[v:v+6] = [.3, -.4, .2, 10., -20., 30.]
        mujoco.mj_forward(m, d)
        external = np.array([.1, .2, .3, .01, .02, .03])
        d.xfrc_applied[eraser] = external
        before_qpos, before_qvel = d.qpos.copy(), d.qvel.copy()
        magnet.apply(m, d)
        wrench = d.xfrc_applied[eraser].copy()
        velocity = np.empty(6)
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_BODY, eraser, velocity, 0)
        power = float(magnet.previous_drag[:3]@velocity[3:] + magnet.previous_drag[3:]@velocity[:3])
        assert power <= 0.
        assert np.linalg.norm(magnet.previous_drag[:3]) <= magnet.max_drag_force+1e-12
        assert np.linalg.norm(magnet.previous_drag[3:]) <= magnet.max_drag_torque+1e-12
        magnet.apply(m, d)
        np.testing.assert_allclose(d.xfrc_applied[eraser], wrench, atol=1e-12)
        np.testing.assert_array_equal(d.qpos, before_qpos)
        np.testing.assert_array_equal(d.qvel, before_qvel)
        d.qpos[q:q+3] += normal*.1
        mujoco.mj_forward(m, d)
        magnet.apply(m, d)
        np.testing.assert_allclose(d.xfrc_applied[eraser], external, atol=1e-12)
        assert not np.any(magnet.previous) and not np.any(magnet.previous_drag)
        passed.append('bounded_passive_drag_preserves_external_wrench_and_pose_and_detaches')

        place(10.)
        env.step(nstep=10)
        with tempfile.TemporaryDirectory() as folder:
            state = Path(folder)/'state.npz'
            env.save_state(state)
            saved_values = np.r_[d.qpos, d.qvel, d.xfrc_applied.ravel(), magnet.previous, magnet.previous_drag]
            env.step(nstep=20)
            env.load_state(state)
            np.testing.assert_array_equal(
                np.r_[d.qpos, d.qvel, d.xfrc_applied.ravel(), magnet.previous, magnet.previous_drag], saved_values)
            env.step(nstep=20)
            expected = np.r_[d.qpos, d.qvel, d.xfrc_applied.ravel(), magnet.previous, magnet.previous_drag]
            env.load_state(state)
            env.step(nstep=20)
            actual = np.r_[d.qpos, d.qvel, d.xfrc_applied.ravel(), magnet.previous, magnet.previous_drag]
            np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-11)
            env.reset()
            assert not np.any(magnet.previous) and not np.any(magnet.previous_drag)
            env.save_state(state)
            with np.load(state, allow_pickle=False) as saved:
                legacy = {key: saved[key] for key in saved.files if key != 'magnetic_previous_drag'}
            np.savez(state, **legacy)
            magnet.previous_drag[:] = 9.
            env.load_state(state)
            assert not np.any(magnet.previous_drag)
        passed.append('reset_saved_state_roundtrip_and_legacy_state_clear_drag')
    return dict(status='passed', checks=passed, actual_asset_trials=trials,
                gui_dds_robot_policy_started=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--humanoidbench-root', type=Path, default=Path('/home/wbc/projects/humanoidbench'))
    parser.add_argument('--candidate-dir', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = run(args.humanoidbench_root, args.candidate_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
