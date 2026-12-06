"""Check I10 unloading against the real source conveyor and carton colliders."""
import argparse
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from g1_humanoidbench_factory_cart import configure_task, apply_mujoco
from g1_scoring_observer import SceneScoringObserver


def run():
    source = ET.parse('/home/wbc/projects/humanoidbench/scenes/factory/scene_g1.xml').getroot()
    root = ET.fromstring('<mujoco><option timestep=".002"/><worldbody><geom type="plane" size="20 20 .1"/></worldbody></mujoco>')
    world = root.find('worldbody')
    for name in ('F03', 'F06', 'F11'):
        body = copy.deepcopy(source.find(f'.//body[@name="{name}"]'))
        for parent in body.iter():
            for node in list(parent):
                if node.tag == 'geom' and node.get('group') != '2':
                    parent.remove(node)
        world.append(body)
    for name, position in (('g1_pelvis', '12 12 .8'), ('g1_left_hand_palm_link', '12 12 1'), ('g1_right_hand_palm_link', '12 13 1')):
        ET.SubElement(world, 'body', name=name, pos=position)
    task = dict(id='I10', objects=['F11', 'F06', 'F03'], constraints=['bimanual_box_carry', 'no_box_handles'])
    configure_task('factory', task)
    apply_mujoco(root, task)
    for parent in root.iter():
        for node in list(parent):
            if node.tag == 'geom' and node.get('group') == '1':
                parent.remove(node)
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    data = mujoco.MjData(model)
    env = SimpleNamespace(model=model, data=data, task=task, catalog={'movable': []}, size=[20.,20.,3.], scene='factory')
    box = model.body('F11').id
    qa = model.jnt_qposadr[model.body_jntadr[box]]

    def probe(position):
        mujoco.mj_resetData(model, data)
        data.qpos[qa:qa+3] = position
        data.qpos[qa+3:qa+7] = [1,0,0,0]
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data, nstep=600)
        assert not data.warning.number.any()
        observer = SceneScoringObserver(env).start()
        observer.capture_step()
        observer.observe()
        passed, evidence = observer._placement('F11', 'F03', 'surface')
        return bool(passed), evidence

    # Rollers top out at0.75m; F03's lamp/control assembly reaches1.08m.
    passed, belt = probe([4.6, 7.1, .753])
    assert passed, belt
    assert belt['destination_support'] and belt['released']
    assert abs(belt['target_region'][0][2]-.75)<1e-9
    passed, frame = probe([4.6, 6.63, .733])
    assert not passed and not frame['destination_support'], frame
    return dict(status='passed', checks=['real_F11_released_stable_on_real_F03_rollers_is_accepted',
        'F03_side_frame_is_not_conveyor_support', 'region_height_is_real_roller_top_not_control_AABB'],
        roller_placement=belt, frame_placement=frame, scope='Isolated real source colliders; no robot execution or live process')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    report = run()
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'status': report['status'], 'checks': len(report['checks'])}))
