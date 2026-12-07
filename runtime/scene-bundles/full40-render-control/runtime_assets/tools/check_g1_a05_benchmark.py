"""Deterministic A05 gates, quality, retries, result persistence and dataset links."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from g1_a05_benchmark import A05Benchmark, load_config
from g1_a05_quality import QualityAccumulator, stage_points
from g1_benchmark_results import BenchmarkResults, BenchmarkEpisodeLinks


def initial():
    return dict(sim_time_s=0., com_z_m=.8, base_x_m=0., base_y_m=0.)


def measurement(t, **updates):
    value = dict(sim_time_s=t, sample_time_s=t-.02, dt=.02, com_z_m=.8,
        base_x_m=0., base_y_m=0., hand_distance_m=.1, hand_contact=False,
        left_contact=False, right_contact=False, robot_contact=False,
        floor_contact=False, furniture_supported=True, bed_supported=True,
        desk_supported=False, inside_desk=False, over_desk=False, finite=True, fallen=False,
        linear_speed_m_s=0., angular_speed_rad_s=0., relative_slip=0., relative_shake=0.,
        hand_acceleration=0., approach_speed=0., target_motion=0., lowering_speed=0.,
        desk_impact=1., placement_motion=0., residual_motion=0., tilt_rad=0.,
        body_sway_rad_s=0., foot_slip_m_s=0., unsupported_s=0.,
        joint_limit_pressure=0., joint_acceleration=0., arm_extension_m=.4,
        robot_furniture_penetration_m=0.)
    value.update(updates)
    return value


class Trial:
    def __init__(self, **kwargs):
        self.b = A05Benchmark(**kwargs)
        self.b.start(initial())
        self.t = 0.

    def feed(self, n=1, **values):
        for _ in range(n):
            self.t += .02
            self.b.observe(measurement(self.t, **values))

    def lift(self, **values):
        self.feed()
        self.feed(51, hand_contact=True, right_contact=True, robot_contact=True,
                  com_z_m=.90, furniture_supported=False, bed_supported=False, **values)
        assert self.b.stage_index == 2

    def table(self):
        self.feed(hand_contact=True, robot_contact=True, com_z_m=.9,
                  furniture_supported=False, bed_supported=False, over_desk=True)
        self.feed(hand_contact=True, robot_contact=True, com_z_m=.9,
                  furniture_supported=True, bed_supported=False, desk_supported=True,
                  over_desk=True, inside_desk=True)

    def release(self, n=101, **values):
        self.feed(n, **{**dict(hand_distance_m=.04, com_z_m=.9, bed_supported=False,
                  desk_supported=True, over_desk=True, inside_desk=True), **values})


class BenchmarkTests(unittest.TestCase):
    def test_weights(self):
        cfg = load_config()
        self.assertAlmostEqual(stage_points(True, 80, 90, 1, cfg), 18.5)
        self.assertEqual(stage_points(False, 80, 90, 1, cfg), 0)
        self.assertIsNone(stage_points(True, None, 90, 1, cfg))

    def test_tabletop_support_rule_version_and_config_validation(self):
        cfg = load_config()
        self.assertEqual(cfg['version'], 'a05-benchmark-v1.2')
        self.assertEqual(cfg['placement_position_rule'], 'tabletop_support')
        snapshot = Trial(config=cfg).b.snapshot()
        self.assertEqual(snapshot['version'], cfg['version'])
        self.assertEqual(snapshot['placement_position_rule'], 'tabletop_support')
        self.assertEqual(snapshot['placement_release_order'], 'either')
        with TemporaryDirectory() as directory:
            path = Path(directory)/'config.json'
            for value in (None, 'full_shape_inside_desk'):
                invalid = dict(cfg)
                if value is None:
                    invalid.pop('placement_position_rule')
                else:
                    invalid['placement_position_rule'] = value
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(ValueError, 'placement_position_rule'):
                    load_config(path)

    def test_full_success_any_hand_and_latched_scores(self):
        for side in ('left', 'right', 'both'):
            t = Trial(); t.feed()
            t.feed(51, hand_contact=True, robot_contact=True, com_z_m=.9,
                   left_contact=side != 'right', right_contact=side != 'left',
                   furniture_supported=False, bed_supported=False)
            t.table(); t.release()
            r = t.b.snapshot()
            self.assertEqual(r['status'], 'SUCCEEDED')
            self.assertTrue(r['score_valid'])
            self.assertTrue(all(s['passed'] and s['score_locked'] for s in r['stages']))
            self.assertGreater(r['score'], 95)
            self.assertFalse(t.b.finish('FAILED', 'manual_reset'))
            self.assertEqual(t.b.snapshot()['score'], r['score'])

    def test_grasp_gap_and_furniture_retry_not_failure(self):
        t = Trial(); t.feed()
        t.feed(25, hand_contact=True, com_z_m=.9, furniture_supported=False, bed_supported=False)
        t.feed(4, com_z_m=.9, furniture_supported=False, bed_supported=False)
        t.feed(23, hand_contact=True, com_z_m=.9, furniture_supported=False, bed_supported=False)
        self.assertTrue(t.b.stages[1]['passed'])
        t.feed(10, com_z_m=.9, bed_supported=False, furniture_supported=True)
        self.assertEqual(t.b.status, 'RUNNING')
        self.assertFalse(t.b.carry_entry)

    def test_long_gap_restarts_hold(self):
        t = Trial(); t.feed()
        t.feed(30, hand_contact=True, com_z_m=.9, furniture_supported=False, bed_supported=False)
        t.feed(7, com_z_m=.9, furniture_supported=False, bed_supported=False)
        t.feed(10, hand_contact=True, com_z_m=.9, furniture_supported=False, bed_supported=False)
        self.assertFalse(t.b.stages[1]['passed'])
        self.assertEqual(t.b.status, 'RUNNING')

    def test_flip_root_motion_is_not_com_lift(self):
        t = Trial(); t.feed()
        t.feed(70, hand_contact=True, furniture_supported=False, bed_supported=False, root_z_m=1.2)
        self.assertFalse(t.b.stages[1]['passed'])

    def test_pushing_and_furniture_support_do_not_terminate_or_award_carry(self):
        t = Trial(); t.feed()
        t.feed(60, hand_contact=True, com_z_m=.9, furniture_supported=True)
        t.feed(over_desk=True, inside_desk=True, desk_supported=True)
        self.assertEqual(t.b.stage_index, 1)
        self.assertEqual(t.b.status, 'RUNNING')

    def test_no_held_carry_or_tabletop_support_does_not_award_place(self):
        t = Trial(); t.lift()
        t.feed(com_z_m=.9, over_desk=True, inside_desk=True, desk_supported=False)
        self.assertFalse(t.b.stages[2]['passed'])
        self.assertFalse(t.b.stages[3]['passed'])
        self.assertEqual(t.b.status, 'RUNNING')

    def test_release_before_table_support_is_allowed(self):
        for release_steps in (4, 20):
            t = Trial(); t.lift()
            t.feed(hand_contact=True, robot_contact=True, com_z_m=.9,
                   furniture_supported=False, bed_supported=False, over_desk=True)
            self.assertTrue(t.b.stages[2]['passed'])
            # Airborne and hand-free must not earn placement on proximity.
            t.feed(release_steps, com_z_m=.9, furniture_supported=False, bed_supported=False,
                   over_desk=True, inside_desk=True, hand_distance_m=.04, linear_speed_m_s=1.6)
            self.assertFalse(t.b.stages[3]['passed'])
            # First tabletop support occurs with NO hand contact.
            t.release(1, linear_speed_m_s=1.6)
            self.assertTrue(t.b.stages[3]['passed'])
            self.assertFalse(t.b.stages[4]['passed'])
            self.assertEqual(t.b.stage_index,4)
            t.release(99)
            self.assertFalse(t.b.terminal)
            t.release(2)
            self.assertEqual(t.b.status,'SUCCEEDED')
            self.assertTrue(t.b.snapshot()['score_valid'])
            self.assertEqual(t.b.snapshot()['placement_release_order'],'either')

    def test_release_first_allows_edge_but_requires_clearance_and_stability(self):
        # Both a margin smaller than 2 cm and an overhanging collision shape
        # can qualify; real target-table support remains mandatory.
        for clearance in (.019, 0., -.03):
            with self.subTest(desk_edge_clearance_m=clearance):
                t = Trial(); t.lift()
                t.feed(hand_contact=True, robot_contact=True, com_z_m=.9,
                       furniture_supported=False, bed_supported=False, over_desk=True)
                edge = dict(inside_desk=False, desk_edge_clearance_m=clearance)
                t.release(1, **edge)
                self.assertTrue(t.b.stages[3]['passed'])
                for invalid in (dict(hand_distance_m=.01), dict(robot_contact=True),
                                dict(angular_speed_rad_s=.3), dict(linear_speed_m_s=.04)):
                    t.release(110, **edge, **invalid)
                    self.assertFalse(t.b.stages[4]['passed'])
                    self.assertEqual(t.b.stable_held, 0.)
                t.release(101, **edge)
                self.assertEqual(t.b.status, 'SUCCEEDED')
                self.assertFalse(t.b.current['inside_desk'])
                self.assertEqual(t.b.current['desk_edge_clearance_m'], clearance)

    def test_place_and_release_do_not_require_inside_desk_measurement(self):
        t = Trial(); t.lift()
        t.feed(hand_contact=True, robot_contact=True, com_z_m=.9,
               furniture_supported=False, bed_supported=False, over_desk=True)
        for index in range(102):
            t.t += .02
            sample = measurement(t.t, com_z_m=.9, bed_supported=False,
                                 desk_supported=True, hand_distance_m=.04)
            sample.pop('inside_desk')
            t.b.observe(sample)
            if index == 0:
                self.assertTrue(t.b.stages[3]['passed'])
                self.assertFalse(t.b.stages[4]['passed'])
        self.assertEqual(t.b.status, 'SUCCEEDED')
        self.assertNotIn('inside_desk', t.b.current)

    def test_airborne_side_or_other_furniture_cannot_award_place(self):
        fixtures = {
            'airborne': dict(furniture_supported=False, bed_supported=False),
            'desk_side': dict(furniture_supported=True, bed_supported=False),
            'other_furniture': dict(furniture_supported=True, bed_supported=True),
        }
        for name, values in fixtures.items():
            with self.subTest(support=name):
                t = Trial(); t.lift()
                t.feed(hand_contact=True, robot_contact=True, com_z_m=.9,
                       furniture_supported=False, bed_supported=False, over_desk=True)
                t.feed(110, com_z_m=.9, over_desk=True, inside_desk=True,
                       desk_supported=False, hand_distance_m=.04, **values)
                self.assertTrue(t.b.stages[2]['passed'])
                self.assertFalse(t.b.stages[3]['passed'])
                self.assertFalse(t.b.stages[4]['passed'])
                self.assertEqual(t.b.status, 'RUNNING')

    def test_release_and_two_second_stability(self):
        t = Trial(); t.lift(); t.table()
        t.release(20, hand_contact=True, robot_contact=True)
        self.assertFalse(t.b.stages[4]['passed'])
        t.release(60)
        t.release(1, linear_speed_m_s=.1)
        self.assertEqual(t.b.stable_held, 0.)
        t.release(99)
        self.assertFalse(t.b.terminal)
        t.release(2)
        self.assertEqual(t.b.status, 'SUCCEEDED')

    def test_target_table_support_loss_restarts_stability(self):
        t = Trial(); t.lift(); t.table()
        t.release(60, inside_desk=False)
        self.assertGreater(t.b.stable_held, 1.)
        t.release(5, desk_supported=False, furniture_supported=True, inside_desk=False)
        self.assertEqual(t.b.stable_held, 0.)
        self.assertEqual(t.b.status, 'RUNNING')
        t.release(99, inside_desk=False)
        self.assertFalse(t.b.terminal)
        t.release(2, inside_desk=False)
        self.assertEqual(t.b.status, 'SUCCEEDED')

    def test_pause_duplicate_samples_and_abort(self):
        t = Trial(); t.feed()
        t.b.pause(); t.b.pause()
        elapsed = t.b.elapsed
        t.b.observe(measurement(100.))
        self.assertEqual(t.b.elapsed, elapsed)
        self.assertEqual(t.b.pause_count, 1)
        t.b.resume(); t.feed()
        self.assertAlmostEqual(t.b.elapsed, .04)
        t.b.observe(measurement(.04))
        self.assertAlmostEqual(t.b.elapsed, .04)
        t.b.finish('ABORTED_SYSTEM', 'DDS')
        self.assertFalse(t.b.finish('FAILED', 'manual_reset'))

    def test_terminal_failures_and_priority(self):
        for key, reason in [('floor_contact', 'object_on_floor'), ('fallen', 'robot_fall')]:
            t = Trial(); t.feed(**{key: True})
            self.assertEqual(t.b.reason, reason)
            self.assertEqual(len(t.b.metrics), 1)
            terminal = t.b.snapshot()
            t.release(150, inside_desk=False)
            self.assertEqual(t.b.snapshot(), terminal)
            self.assertEqual(len(t.b.metrics), 1)
        t = Trial(); t.t = 179.99; t.feed()
        self.assertEqual(t.b.reason, 'timeout')

    def test_terminal_transport_faults_preserve_result_and_retry(self):
        import glfw
        from g1_sonic_demo import wait_benchmark_result
        t = Trial(); t.b.finish('FAILED', 'timeout')
        keys = []
        class Viewer:
            def is_running(self): return True
            def sync(self, render=True): keys.append(glfw.KEY_R)
        class Sonic:
            def _exchange_once(self, *args, **kwargs): raise RuntimeError('test DDS lost')
        class Capture:
            def announce(self, *args, **kwargs): raise RuntimeError('test capture lost')
        c = SimpleNamespace(data=SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1)), snapshot=lambda:None)
        self.assertTrue(wait_benchmark_result(Viewer(), Sonic(), c, Capture(), t.b, keys))
        self.assertEqual(t.b.reason, 'timeout')
        self.assertEqual(t.b.status, 'FAILED')

    def test_terminal_ui_keeps_capture_pending_and_physics_frozen(self):
        import glfw
        from g1_sonic_demo import wait_benchmark_result
        for status in ('SUCCEEDED','FAILED','ABORTED_SYSTEM'):
            t = Trial(); t.b.finish(status,'fixture')
            keys, announced = [], []
            data = SimpleNamespace(qpos=np.zeros(1),qvel=np.zeros(1),ctrl=np.zeros(1),time=7.)
            class Viewer:
                def is_running(self): return True
                def sync(self,render=True): keys.append(glfw.KEY_R)
            class Sonic:
                def _exchange_once(self,*args,**kwargs): pass
            capture = SimpleNamespace(announce=lambda state:announced.append(state))
            controller = SimpleNamespace(data=data,snapshot=lambda:None)
            self.assertTrue(wait_benchmark_result(Viewer(),Sonic(),controller,capture,t.b,keys))
            self.assertEqual(announced,['benchmark_finished'])
            self.assertEqual(data.time,7.)
            self.assertEqual(data.qpos[0],0.)
            self.assertEqual(data.qvel[0],0.)
            self.assertEqual(data.ctrl[0],0.)
            self.assertEqual(t.b.status,status)

    def test_quality_degrades_and_repeats_deterministically(self):
        cfg = load_config()
        def result(slip, tilt):
            a = QualityAccumulator('grasp_lift', cfg)
            for i in range(100):
                a.add(measurement(i*.02, holding_window=True, hand_contact=True,
                                  relative_slip=slip, tilt_rad=tilt), .02)
            return a.result()
        good = result(.001, .1); bad = result(.03, .6)
        self.assertEqual(good, result(.001, .1))
        self.assertGreater(good['operation_quality'], bad['operation_quality'])
        self.assertGreater(good['robot_quality'], bad['robot_quality'])

    def test_results_reset_ids_no_trajectory_and_transport_loss_link(self):
        with TemporaryDirectory() as directory:
            cfg = load_config(); store = BenchmarkResults(directory, cfg, {})
            t = Trial(config=cfg, run_id=store.run_id, attempt_id=store.allocate())
            store.started(t.b, {})
            t.feed(); t.b.finish('FAILED', 'manual_reset')
            first = store.save(t.b)
            self.assertEqual(first, store.save(t.b))
            saved_result = json.loads(Path(first['result_path']).read_text())
            self.assertEqual(saved_result['version'], 'a05-benchmark-v1.2')
            self.assertEqual(saved_result['placement_position_rule'], 'tabletop_support')
            t2 = Trial(config=cfg, run_id=store.run_id, attempt_id=store.allocate())
            t2.b.finish('ABORTED_SYSTEM', 'DDS'); store.save(t2.b)
            summary = json.loads((store.root/'summary.json').read_text())
            self.assertEqual(summary['valid_attempts'], 1)
            self.assertEqual(summary['system_aborts'], 1)
            self.assertEqual(summary['success_rate'], 0.)
            self.assertFalse(list(Path(directory).rglob('trajectory.npz')))
            metrics = np.load(Path(first['result_path']).with_name('metrics.npz'), allow_pickle=False)
            self.assertEqual(metrics['values'].shape[0], 1)
            # Lost terminal PUB: dataset save reconciles its previously linked
            # local result, including discarded/partial episodes.
            exporter = SimpleNamespace(meta=SimpleNamespace(root=Path(directory)/'dataset',
                info={'discarded_episode_indices': [0]}), episode_buffer={'episode_index': 0, 'size': 2})
            exporter.save_episode = lambda: None
            links = BenchmarkEpisodeLinks(exporter)
            pending = {**first, 'status': 'RUNNING'}
            links.observe({'benchmark': pending})
            links.frame(0, True, 'epoch')
            exporter.save_episode()
            saved = json.loads((exporter.meta.root/'meta/benchmark_episodes/episode_000000.json').read_text())
            self.assertEqual(saved['benchmark_result']['reason'], 'manual_reset')
            self.assertTrue(saved['discarded'])
            self.assertFalse(saved['accepted_expert'])
            links.observe({'simulation_epoch': 'another-task', 'simulation_state': 'running'})
            links.frame(1, True, 'another-task')
            self.assertNotIn(1, links.bindings)


if __name__ == '__main__':
    unittest.main(verbosity=2)
