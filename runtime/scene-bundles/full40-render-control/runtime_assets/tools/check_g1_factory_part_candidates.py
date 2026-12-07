"""I11--I13 accept any one matching source piece into one shared cart bin.

The compact fixtures use actual MuJoCo contacts with the production observer.
Set-free operations control the trials; contact evidence and phase results are
never mocked. Synthetic wide, shallow basins and simple flat test pieces
exercise the observer independently of the final authored CAD geometry.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import unittest

import mujoco

from check_g1_scoring_observer import sample, set_free, toy
from g1_scoring_observer import SceneScoringObserver

EVIDENCE={'successful_candidates':[], 'source_clearance_cases':[]}
VERSION = 'factory-wide-flat-real-parts-20261121-v1'
SOURCE_MODELS = {
    4: {'source': 'Intrinsic IPD', 'object_id': 8, 'name': '带毂链轮', 'scale': 1.4, 'count': 12},
    5: {'source': 'Intrinsic IPD', 'object_id': 11, 'name': '多孔气动歧管', 'scale': 1., 'count': 6},
    6: {'source': 'Intrinsic IPD', 'object_id': 20, 'name': '桥形安装架', 'scale': 1., 'count': 6},
}
SOURCE_DEPTHS = (.06, .10)
RECEIVER_FLOOR_M = .006
RECEIVER_HEIGHT_M = .071
RECEIVER_INTERNAL_DEPTH_M = .065

HAND_AWAY = (4., 4., 1.)
ABOVE = (2., 2., 1.10)
PLACED = (2., 2., .75+RECEIVER_FLOOR_M+.01-.0001)
WRONG_BIN = (3., 2., PLACED[2])


def basin(name, pos, depth=.18, *, floor=.012, width=.35):
    half_width = width/2
    wall_y = half_width-.007
    return f'''<body name="{name}" pos="{pos}">
      <geom name="{name}_bottom" type="box" pos="0 0 {floor/2}" size=".3 {half_width} {floor/2}"/>
      <geom type="box" pos="-.293 0 {depth/2}" size=".007 {half_width} {depth/2}"/>
      <geom type="box" pos=".293 0 {depth/2}" size=".007 {half_width} {depth/2}"/>
      <geom type="box" pos="0 -{wall_y} {depth/2}" size=".286 .007 {depth/2}"/>
      <geom type="box" pos="0 {wall_y} {depth/2}" size=".286 .007 {depth/2}"/>
     </body>'''


def fixture(typ, *, source_depth=.06):
    task = f'I{typ+10:02d}'
    typ += 3  # Logical source groups 4/5/6 contain the three real industrial CAD types.
    pieces = [f'F31_part_{typ}_{n}' for n in range(SOURCE_MODELS[typ]['count'])]
    other = f'F31_part_{typ%6+1}_0'
    correct, wrong, source = 'F32_bin', 'unrelated_container', f'F31_bin_{typ}'
    xml = '<mujoco><worldbody><geom type="plane" size="5 5 .1"/>'
    xml += basin(source, '1 1 .75', source_depth)
    xml += ('<body name="F32_cart"><geom name="cart_deck" type="box" '
            'pos="2 2 .7425" size=".55 .5 .0075"/>'
            + basin(correct, '2 2 .75', RECEIVER_HEIGHT_M, floor=RECEIVER_FLOOR_M, width=.37) + '</body>')
    xml += basin(wrong, '3 2 .75', RECEIVER_HEIGHT_M, floor=RECEIVER_FLOOR_M, width=.37)
    for n, name in enumerate([*pieces, other]):
        # All accepted candidates initially lie flat inside the source, spaced
        # in a 4x3 grid. The wrong type starts separately on the floor.
        xyz = (.805+.13*(n%4), .9+.1*(n//4), .772) if name != other else (3.8, 3., .01)
        xml += f'''<body name="{name}" pos="{' '.join(map(str,xyz))}"><freejoint/>
        <geom type="box" size=".03 .02 .01" mass=".12"/></body>'''
    xml += '''<body name="g1_pelvis" pos="4 4 .8"/>
      <body name="g1_right_hand_palm_link" pos="4 4 1"><geom type="box" size=".03 .03 .03"/></body>
      </worldbody></mujoco>'''
    goals = {'placement': {correct: {'local_min': [-.286, -.171, RECEIVER_FLOOR_M],
                                     'local_max': [.286, .171, RECEIVER_HEIGHT_M]}}}
    env = toy(xml, task, [pieces[0], correct, source, 'F32_cart'], goals=goals)
    env.scene = 'factory'
    env.task['scoring_condition_version'] = VERSION
    env.task['scoring_candidates'] = pieces
    observer = SceneScoringObserver(env).start()
    initial = sample(observer, 0.)
    assert not initial['terminal'] and observer.selected_object is None, initial
    return env, observer, pieces, other


def move(env, name, position, *, held=False):
    set_free(env, name, position)
    hand = env.model.body('g1_right_hand_palm_link').id
    env.model.body_pos[hand] = ((position[0]-.0599, position[1], position[2]) if held else HAND_AWAY)
    mujoco.mj_forward(env.model, env.data)


def samples(observer, first, last):
    result = None
    for tick in range(first, last+1):
        result = sample(observer, tick*.05)
    return result


def acquire(env, observer, name):
    move(env, name, ABOVE, held=True)
    return samples(observer, 1, 12)


class FactoryPartCandidatesTests(unittest.TestCase):
    def test_all_three_tasks_share_exactly_one_receiving_bin(self):
        targets=[]
        for typ in range(1,4):
            env, ob, pieces, _ = fixture(typ)
            self.assertEqual(len(pieces),SOURCE_MODELS[typ+3]['count'])
            targets.append(ob.objects[1])
            bins=[env.model.body(i).name for i in range(env.model.nbody)
                  if env.model.body(i).name.startswith('F32_bin')]
            self.assertEqual(bins,['F32_bin'])
            self.assertEqual(ob.rules[0]['source_bin'],f'F31_bin_{typ+3}')
        self.assertEqual(targets,['F32_bin']*3)

    def test_every_candidate_can_complete_each_new_left_task(self):
        for typ in range(1, 4):
            for n in range(SOURCE_MODELS[typ+3]['count']):
                with self.subTest(type=typ, candidate=n):
                    env, ob, pieces, _ = fixture(typ)
                    chosen = pieces[n]
                    self.assertEqual(ob.object_candidates, pieces)
                    held = acquire(env, ob, chosen)
                    self.assertEqual(ob.selected_object, chosen)
                    self.assertTrue(held['phases'][f'I{typ+10:02d}-01']['complete'], held)
                    self.assertTrue(held['phases'][f'I{typ+10:02d}-02']['complete'], held)
                    move(env, chosen, PLACED)
                    result = samples(ob, 13, 38)
                    self.assertTrue(result['terminal'], result)
                    self.assertEqual({p['evidence']['object'] for p in result['phases'].values()}, {chosen})
                    self.assertTrue(result['terminal_evidence'][f'I{typ+10:02d}-03']['destination_support'])
                    EVIDENCE['successful_candidates'].append(dict(
                        task_id=f'I{typ+10:02d}',part_type=typ+3,
                        real_asset_semantic_binding=SOURCE_MODELS[typ+3],candidate=chosen,
                        selected_object=ob.selected_object,destination=ob.objects[1],
                        terminal=result['terminal'],
                        terminal_evidence=result['terminal_evidence'][f'I{typ+10:02d}-03']))

    def test_unrelated_container_never_finishes(self):
        for typ in range(1, 4):
            with self.subTest(type=typ):
                env, ob, pieces, _ = fixture(typ)
                acquire(env, ob, pieces[0])
                move(env, pieces[0], WRONG_BIN)
                result = samples(ob, 13, 40)
                self.assertFalse(result['terminal'], result)
                evidence = result['terminal_evidence'][f'I{typ+10:02d}-03']
                self.assertFalse(evidence['destination_support'], evidence)
                self.assertFalse(evidence['location_ok'], evidence)

    def test_cart_deck_outside_shared_bin_never_finishes(self):
        for typ in range(1,4):
            with self.subTest(type=typ):
                env, ob, pieces, _ = fixture(typ)
                acquire(env,ob,pieces[0])
                move(env,pieces[0],(2.,2.35,.7599))
                result=samples(ob,13,40)
                ev=result['terminal_evidence'][f'I{typ+10:02d}-03']
                self.assertFalse(result['terminal'],result)
                self.assertFalse(ev['destination_support'],ev)
                self.assertFalse(ev['location_ok'],ev)

    def test_wrong_type_never_selects(self):
        for typ in range(1, 4):
            with self.subTest(type=typ):
                env, ob, _, other = fixture(typ)
                acquire(env, ob, other)
                move(env, other, PLACED)
                result = samples(ob, 13, 40)
                self.assertIsNone(ob.selected_object)
                self.assertFalse(result['terminal'], result)

    def test_grasp_and_deposit_cannot_mix_candidate_identities(self):
        env, ob, pieces, _ = fixture(1)
        acquire(env, ob, pieces[0])
        move(env, pieces[0], (.5, 3., .8))
        move(env, pieces[1], PLACED)
        result = samples(ob, 13, 40)
        self.assertEqual(ob.selected_object, pieces[0])
        self.assertFalse(result['terminal'], result)

    def test_direct_deposit_without_acquisition_never_finishes(self):
        env, ob, pieces, _ = fixture(1)
        move(env, pieces[0], PLACED)
        result = samples(ob, 1, 35)
        self.assertIsNone(ob.selected_object)
        self.assertFalse(result['terminal'], result)

    def test_shallow_source_requires_entire_part_to_clear_actual_rim(self):
        for depth in SOURCE_DEPTHS:
            for typ in range(1,4):
                with self.subTest(source_depth=depth,type=typ):
                    env, ob, pieces, _ = fixture(typ,source_depth=depth)
                    # The object moves enough to satisfy displacement/lift and
                    # has no support, but its lower surface still overlaps the
                    # measured rim envelope. A partial extraction must fail.
                    move(env,pieces[0],(1.08,1.,.75+depth+.005),held=True)
                    result=samples(ob,1,12)
                    ev=result['phases'][f'I{typ+10:02d}-01']['evidence']
                    self.assertTrue(ev['no_environment_support'],ev)
                    self.assertGreater(ev['displacement_m'],.04)
                    self.assertFalse(ev['fully_outside_source_bin'],ev)
                    self.assertIsNone(ob.selected_object)
                    # The entire collision envelope now clears that exact rim.
                    move(env,pieces[0],(1.,1.,.75+depth+.05),held=True)
                    result=samples(ob,13,24)
                    self.assertEqual(ob.selected_object,pieces[0])
                    self.assertTrue(result['phases'][f'I{typ+10:02d}-01']['complete'],result)
                    EVIDENCE['source_clearance_cases'].append(dict(
                        task_id=f'I{typ+10:02d}',synthetic_source_depth_m=depth,
                        supported=False,partial_clearance_rejected=not ev['fully_outside_source_bin'],
                        full_clearance_accepted=True,selected_object=ob.selected_object))

    def test_hold_support_and_full_stability_time_required(self):
        for condition in ('held', 'airborne', 'floating_below_rim', 'short_hold'):
            with self.subTest(condition=condition):
                env, ob, pieces, _ = fixture(1)
                acquire(env, ob, pieces[0])
                position = ((2., 2., .95) if condition == 'airborne' else
                            (2., 2., .796) if condition == 'floating_below_rim' else PLACED)
                move(env, pieces[0], position,
                     held=condition == 'held')
                result = samples(ob, 13, 30 if condition == 'short_hold' else 40)
                self.assertFalse(result['terminal'], result)
                evidence = result['terminal_evidence']['I11-03']
                if condition == 'held':
                    self.assertFalse(evidence['released'], evidence)
                elif condition in ('airborne', 'floating_below_rim'):
                    self.assertFalse(evidence['destination_support'], evidence)
                    if condition == 'floating_below_rim':
                        self.assertTrue(evidence['location_ok'], evidence)
                else:
                    self.assertTrue(evidence['released'] and evidence['destination_support'], evidence)
                    self.assertTrue(samples(ob, 31, 40)['terminal'])


def main():
    from g1_task_scoring import RUBRIC_PATH
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path(
        '/home/wbc/projects/humanoidbench/artifacts/task_expansion_20261121/factory_candidates_wide_flat_validation.json'))
    args=parser.parse_args()
    assert RUBRIC_PATH.name == 'g1_task_scoring_rubric_20261121_wide_flat_parts.json', RUBRIC_PATH
    stream=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(FactoryPartCandidatesTests)
    result=unittest.TextTestRunner(stream=stream,verbosity=2).run(suite)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.with_suffix('.log').write_text(stream.getvalue())
    report=dict(status='passed' if result.wasSuccessful() else 'failed',
        tests_run=result.testsRun,failures=len(result.failures),errors=len(result.errors),
        method='Production SceneScoringObserver with genuine solved MuJoCo hand/object/container contacts',
        fixture_scope='Synthetic wide shallow basins, flat cuboid test pieces and controlled poses; real CAD names are semantic bindings only, not final authored geometry or autonomous robot execution',
        synthetic_source_depths_m=list(SOURCE_DEPTHS),shared_destination='F32_bin',
        synthetic_receiver_dimensions_m=[.60,.37,RECEIVER_HEIGHT_M],
        synthetic_receiver_floor_z_m=RECEIVER_FLOOR_M,
        synthetic_receiver_effective_depth_m=RECEIVER_INTERNAL_DEPTH_M,
        receiver_deck_interface='Synthetic cart deck top and receiver bottom both at world z=.75; true coincident support geometry',
        candidate_counts={f'I{typ+7:02d}':m['count'] for typ,m in SOURCE_MODELS.items()},
        accepted_candidate_count=sum(m['count'] for m in SOURCE_MODELS.values()),
        real_source_model_binding=SOURCE_MODELS,
        scoring_condition_version=VERSION,
        current_rubric_path=str(RUBRIC_PATH),
        current_rubric_sha256=hashlib.sha256(RUBRIC_PATH.read_bytes()).hexdigest(),
        evidence=EVIDENCE)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(stream.getvalue(),end='')
    print('Evidence:',args.output)
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    raise SystemExit(main())
