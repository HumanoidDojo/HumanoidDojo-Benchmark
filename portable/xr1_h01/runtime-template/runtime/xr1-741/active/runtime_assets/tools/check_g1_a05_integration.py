"""Native-model A05 measurements/lifecycle checks without PICO or external DDS.

Geometric probes move test copies of qpos to exercise contacts; they are NOT
robot task executions, demonstrations, or expert success evidence.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

from check_reference_apartment_scene import make
from g1_a05_benchmark import A05Benchmark, A05Observer, load_config
from g1_a05_measurements import A05Measurements
from g1_sonic_demo import wait_benchmark_result


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    cfg = load_config()
    report = {'status': 'failed', 'live_sonic_pico_tested': False, 'task_execution_tested': False,
              'version': cfg['version'], 'placement_position_rule': cfg['placement_position_rule']}
    baseline, env = make('A05'), make('A05')
    try:
        c = env.robots[0].composite_controller
        m, d = c.model, c.data
        measure = A05Measurements(m, d, c, cfg)
        benchmark = A05Benchmark(cfg)
        benchmark.start(measure.initial())
        env.benchmark_observer = A05Observer(measure, benchmark)
        times = [[], []]
        for step in range(10):
            for index, scene in enumerate((baseline, env)):
                start = time.perf_counter()
                scene.step(scene.robots[0].composite_controller.create_action())
                times[index].append(time.perf_counter()-start)
            for key in ('qpos', 'qvel', 'ctrl', 'qacc_warmstart'):
                np.testing.assert_array_equal(getattr(env.sim.data, key), getattr(baseline.sim.data, key))
        assert len(benchmark.metrics) == 100
        assert measure.latest['bed_supported'] and not measure.latest['floor_contact']
        assert measure.latest['sample_time_s'] < measure.latest['sim_time_s']
        settled_on_bed = dict(measure.latest)
        report['physical_equivalence'] = {'bitwise_equal': True, 'physical_samples': len(benchmark.metrics),
            'control_steps': 10, 'simulation_s': float(d.time),
            'baseline_mean_ms': float(np.mean(times[0])*1000),
            'observed_mean_ms': float(np.mean(times[1])*1000),
            'observer': env.benchmark_observer.timings}
        env.benchmark_observer = None
        env.reset()
        from g1_sonic_demo import initialize_pose
        initialize_pose(env, 0.)
        state = np.empty(mujoco.mj_stateSize(m, mujoco.mjtState.mjSTATE_INTEGRATION))
        mujoco.mj_getState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
        toy_address = int(m.jnt_qposadr[m.joint('task_toy_free').id])

        def probe(position, quat=None):
            mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
            if position is not None:
                d.qpos[toy_address:toy_address+3] = position
                d.qpos[toy_address+3:toy_address+7] = quat if quat is not None else [1, 0, 0, 0]
            mujoco.mj_forward(m, d)
            sampler = A05Measurements(m, d, c, cfg)
            initial_com = d.xipos[sampler.toy].copy()
            sampler.begin_substep()
            mujoco.mj_step(m, d)
            value = sampler.end_substep()
            assert abs(value['com_z_m']-initial_com[2]) < 1e-12
            return value

        on_desk = probe([7.62, 11.45, .8409])
        assert on_desk['inside_desk'] and on_desk['desk_supported']
        assert not on_desk['hand_contact'] and not on_desk['floor_contact']
        edge = probe([7.87, 11.45, .8409])
        assert not edge['inside_desk'], 'Edge probe must exercise an overhanging collision shape'
        assert edge['desk_supported'], 'Edge probe must retain actual tabletop support'
        assert edge['desk_edge_clearance_m'] < 0., 'Probe should exceed the tabletop boundary'
        airborne = probe([7.62, 11.45, 1.1])
        assert not airborne['desk_supported'] and not airborne['furniture_supported']
        desk_side = probe([7.91, 11.45, .73])
        assert not desk_side['desk_supported'], 'Desk side contact counted as tabletop support'
        # Use the settled bed contact above; freshly reset poses can start a
        # fraction above the mattress before their first supporting contact.
        on_bed = settled_on_bed
        assert on_bed['bed_supported'] and not on_bed['desk_supported']
        # Feed native geometry/contact probes to a gate fixture. Earlier gates
        # use synthetic measurements; this is not a real robot demonstration.
        from check_g1_a05_benchmark import Trial
        for name, value, expected in (('edge', edge, True), ('airborne', airborne, False),
                                      ('desk_side', desk_side, False), ('bed', on_bed, False)):
            trial = Trial(config=cfg)
            trial.lift()
            trial.feed(hand_contact=True, robot_contact=True, com_z_m=.9,
                       furniture_supported=False, bed_supported=False, over_desk=True)
            sample = {key: val for key, val in value.items()
                      if key not in ('sim_time_s', 'sample_time_s', 'dt')}
            trial.feed(**sample)
            assert trial.b.stages[3]['passed'] == expected, name
            assert trial.b.status == 'RUNNING', (name, trial.b.reason)
        floor = probe([7.1, 6.1, .0809])
        assert floor['floor_contact']
        hands = {}
        for side in ('left', 'right'):
            mujoco.mj_setState(m, d, state, mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(m, d)
            sampler = A05Measurements(m, d, c, cfg)
            palm = sampler.hand_body[side]
            position = d.xpos[palm].copy()
            value = probe(position)
            assert value[side+'_contact'], (side, value)
            assert value['hand_contact']
            hands[side] = True
        report['contact_geometry_probes'] = dict(tabletop_support=True,
            overhanging_shape_with_tabletop_support_passes_place=True,
            edge_margin_diagnostic_only=True, edge_clearance_m=edge['desk_edge_clearance_m'],
            airborne_rejected=True, side_not_support=True, other_furniture_rejected=True,
            earlier_stage_gates_use_synthetic_fixture=True, floor_contact=True, either_hand_contact=hands,
            no_grasp_force_or_finger_configuration_gate=True, sample_kinematics_time_aligned=True)
        # Terminal UI loop must not take a physical step, apply controls, or
        # change the terminal outcome, even if DDS continues to exchange.
        import glfw
        frozen = {key: getattr(d, key).copy() for key in ('qpos', 'qvel', 'ctrl')}
        frozen_time = float(d.time)
        keys = []
        class Viewer:
            def is_running(self): return True
            def sync(self, render=True): keys.append(glfw.KEY_R)
        class Sonic:
            count = 0
            def _exchange_once(self, state, pace=False): self.count += 1
        sonic = Sonic()
        benchmark.finish('FAILED', 'object_on_floor')
        assert wait_benchmark_result(Viewer(), sonic, c, None, benchmark, keys)
        assert d.time == frozen_time
        for key, value in frozen.items(): np.testing.assert_array_equal(getattr(d, key), value)
        assert benchmark.reason == 'object_on_floor' and sonic.count > 0
        report['terminal_freeze'] = dict(physics_unchanged=True, controls_unchanged=True,
            DDS_heartbeat_advances=True, R_returns_retry=True)
    finally:
        baseline.close(); env.close()

    # Exercise the actual argument routing/run/R rebuild, replacing only the
    # external SONIC process. Short timeout is a TEST configuration.
    import g1_sonic_demo as launcher
    config = load_config()
    config['timeout_sim_s'] = .04
    config['version'] = 'a05-integration-short-timeout-test-only'
    config_path = output/'test-config.json'
    config_path.write_text(json.dumps(config))
    starts = []
    class NoDDS:
        def __init__(self, *args, **kwargs):
            self.teleop = True; self.teleop_status = np.array([0., 0., 0., 0., 1., 1.])
            self.wall_anchor = None; self.sim_anchor = 0.; self.tracking_loss = 'stop'
            self.pose_pauses = []; self.tracking_waits = []
        def activate(self, controller, **kwargs):
            starts.append(controller.data.qpos.copy())
            controller.last_command = np.zeros(225)
            self.wall_anchor = time.monotonic(); self.sim_anchor = controller.data.time
        def close(self): pass
    with patch.object(launcher, 'SonicProcess', NoDDS), \
         patch.object(launcher, 'wait_benchmark_result', side_effect=[True, False]):
        launcher.main(['--layout', '102', '--style', '103', '--apartment-task', 'A05',
            '--teleop-source', 'external', '--headless', '--benchmark-config', str(config_path),
            '--output-dir', str(output/'launcher')])
    assert len(starts) == 2
    np.testing.assert_array_equal(starts[0], starts[1])
    summaries = list((output/'launcher/benchmark').glob('*/summary.json'))
    assert len(summaries) == 1
    summary = json.loads(summaries[0].read_text())
    assert summary['valid_attempts'] == 2 and summary['success_rate'] == 0.
    assert all(attempt['reason'] == 'timeout' for attempt in summary['attempts'])
    assert (output/'launcher/resets/001/report.json').is_file()
    assert not list(output.rglob('trajectory.npz'))
    report['actual_launcher'] = dict(auto_A05_routing=True, timeout_latched=True,
        R_rebuild_same_complete_state=True, attempts_preserved_outside_resets=True,
        external_DDS_replaced=True, attempt_count=2, no_trajectory_file=True)
    # Input callbacks must escape their waiting loop on system interruption;
    # an explicit operator stop should exit directly after saving the failure.
    class LostTracking(NoDDS):
        def activate(self, controller, **kwargs):
            super().activate(controller, **kwargs)
            controller.create_action = lambda **kwargs: self.on_tracking_wait()
    class OperatorStop(NoDDS):
        def activate(self, controller, **kwargs):
            super().activate(controller, **kwargs)
            def stop(**kwargs): raise launcher.TeleopStopped('Remote stop received')
            controller.create_action = stop
    for name, replacement, expected, reason in (
            ('tracking', LostTracking, 'ABORTED_SYSTEM', 'tracking_lost'),
            ('operator-stop', OperatorStop, 'FAILED', 'user_stop')):
        with patch.object(launcher, 'SonicProcess', replacement), \
             patch.object(launcher, 'wait_benchmark_result', return_value=False) as wait:
            launcher.main(['--layout','102','--style','103','--apartment-task','A05',
                '--teleop-source','external','--headless','--output-dir',str(output/name)])
            assert wait.call_count == (1 if name == 'tracking' else 0)
        result = json.loads(next((output/name/'benchmark').glob('*/attempts/*/result.json')).read_text())
        assert result['status'] == expected and result['reason'] == reason
    report['input_interruptions'] = dict(tracking_aborts_immediately=True, operator_stop_exits=True)
    report['status'] = 'passed'
    (output/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    main(parser.parse_args().output_dir)
