"""I10 required loading/unloading grasp boundaries, without a running scene.

Material anchors use solved MuJoCo fixture contacts. Contact-cycle and retry
checks use explicitly declared telemetry; neither is a robot demonstration.
"""
from copy import deepcopy
import sys
import unittest

import mujoco
import numpy as np

sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from check_g1_motion_quality import initial, sample
from check_i10_cart_to_conveyor import Scenario
from g1_motion_quality import MotionQualityAccumulator
from g1_motion_quality_observer import MotionQualityObserver


class I10QualityCycleTests(unittest.TestCase):
    def test_required_unload_establishes_new_material_region_once(self):
        case = Scenario()
        quality = MotionQualityObserver(case.env, case.observer)
        quality.m, quality.d = case.env.model, case.env.data
        quality.task_id, quality.rules = 'I10', deepcopy(case.observer.rules)
        quality.ids = {name: quality.m.body(name).id for name in ('F11', 'F06', 'F03')}
        quality.groups = {name: np.array(sorted(case.observer.groups[name]), dtype=int)
                          for name in quality.ids}
        quality._object_body_ids = {name: set(map(int, ids)) for name, ids in quality.groups.items()}
        quality.robot_ids = np.array(case.observer.robot_bodies, dtype=int)
        quality._robot_body_ids = set(map(int, quality.robot_ids))
        quality.pelvis = case.observer.pelvis
        quality.hand_ids = {side: quality.m.body('g1_' + side + '_hand_palm_link').id
                            for side in ('left', 'right')}
        quality.foot_ids = dict(left=-1, right=-1)
        quality.flexes = dict.fromkeys(quality.ids, -1)
        quality.qa = quality.va = np.array([], dtype=int)
        quality.joint_names = []
        quality._anchors, quality._previous_points = {}, {}
        quality._initial_pelvis_up = np.array([0., 0., 1.])
        quality._phase_history = {f'I10-{i:02d}': dict(complete_latched=False) for i in range(1, 7)}
        quality._i10_unload_cycle_started = False

        def measure():
            frame = case.observer.quality_contact_frame()
            quality._last_frame = (frame['sequence'], frame['sim_time'])
            quality._contact_events = frame['contacts']
            return quality._sample_state()

        case.box([1., 1., .9], held=True)
        case.advance()
        first = measure()
        old = {side: deepcopy(quality._anchors['F11', side]) for side in ('left', 'right')}
        self.assertTrue(all(first['objects']['F11']['relative_to'][side]['available'] for side in old))
        quality.set_phase_context({'phases': {'I10-04': {'complete': True}}})
        self.assertFalse(any(('F11', side) in quality._anchors for side in old))

        case.box([3., 1., .98], held=True)
        for side in old:
            quality.m.body_pos[quality.hand_ids[side], 2] += .05
        mujoco.mj_forward(quality.m, quality.d)
        case.advance(2)
        second = measure()
        for side in old:
            new = quality._anchors['F11', side]
            self.assertGreater(np.linalg.norm(new[2]-old[side][2]), .02)
            self.assertTrue(second['objects']['F11']['relative_to'][side]['contact'])
            self.assertTrue(second['objects']['F11']['relative_to'][side]['available'])
        established = deepcopy(quality._anchors)
        # Later contexts and genuine retries retain the new material witness.
        quality.set_phase_context({'phases': {'I10-04': {'complete': True}, 'I10-05': {'complete': False}}})
        for key in established:
            self.assertEqual(quality._anchors[key][:2], established[key][:2])
            np.testing.assert_array_equal(quality._anchors[key][2], established[key][2])

    def test_contact_cycle_preserves_evidence_and_charges_only_real_unload_retry(self):
        state = initial()
        state['task_id'] = 'I10'
        engine = MotionQualityAccumulator('I10', initial_state=state)
        now = 0.

        def stream(pid, *, sides=('left', 'right'), support=False, planned=False,
                   kind='acquire', cycle=1, count=50):
            nonlocal now
            for _ in range(count):
                value = sample(now, x=0., pid=pid, task='I10', kind=kind)
                phase = value['phases'][0]
                phase.update(hand_requirement='both', maintain_contact=not planned,
                             holding_expected=not planned, planned_release=planned,
                             current=bool(sides) and not support,
                             relations=[], relationship_expected=False)
                if cycle == 2:
                    phase.update(acquisition_cycle=2, acquisition_cycle_start_phase='I10-04')
                obj = value['objects']['box']
                obj.update(position=[0., 0., .8 if support else 1.], contacted_hands=list(sides))
                obj['grasp_support'] = dict(available=True, arm_contact_sides=list(sides),
                    arm_normal_force_n={side: 10. if side in sides else 0. for side in ('left', 'right')},
                    side_upward_load_n={side: 5. for side in sides}, externally_supported=support,
                    root_motion_type='free', independent_free_root=True,
                    external_support_force_z_n=10. if support else 0., weight_n=10., minimum_contact_force_n=.1)
                value['contacts'] = dict(available=True, dt_s=.01, groups={side: dict(
                    object_id='box', side=side, robot_body='g1_' + side + '_hand_palm_link',
                    category='hand_object', normal_impulse_ns=.1, peak_force_n=10.) for side in sides})
                engine.add_sample(value)
                now += .01

        # Establish a genuine first-carry retry to prove reset preserves history.
        stream('I10-01')
        stream('I10-01', sides=())
        stream('I10-01')
        self.assertEqual([e['code'] for e in engine.recoverable.events], ['regrasp'])
        original = deepcopy(engine.snapshot()['phase_quality']['I10-01'])
        stream('I10-02', sides=(), support=True, planned=True, kind='place')
        self.assertTrue(engine._hand_contacts['box', 'left']['lost'])
        stream('I10-05', sides=(), support=True, cycle=2)
        stream('I10-05', support=True, cycle=2)
        stream('I10-05', cycle=2)
        self.assertEqual(engine.phases['I10-05'].contact_budgets['loss'], 0.)
        self.assertEqual([e['code'] for e in engine.recoverable.events], ['regrasp'])
        self.assertEqual(engine.snapshot()['phase_quality']['I10-01'], original)

        # Cycle 2 remains armed: a real interruption is not waived or reset.
        stream('I10-05', sides=(), cycle=2)
        stream('I10-05', cycle=2)
        self.assertGreater(engine.phases['I10-05'].contact_budgets['loss'], 0.)
        self.assertEqual([e['code'] for e in engine.recoverable.events], ['regrasp', 'regrasp'])


if __name__ == '__main__':
    unittest.main()
