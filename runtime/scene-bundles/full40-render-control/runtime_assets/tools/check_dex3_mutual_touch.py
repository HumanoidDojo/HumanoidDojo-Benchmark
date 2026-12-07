"""Press actual Dex3 fingertips together and check both tactile surfaces.

Four same-hand thumb opposition trials plus two cross-hand index/middle trials.
Only a test fixture is created; no production assets or datasets are modified.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')

import av
import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import brentq

from g1_tactile import SimTaxels
from g1_tactile_view import TactileDisplay
from g1_taxel_layout import ASSETS, load_layout

DT, FPS, DURATION = .002, 25, 7.
FINGERS = ('thumb', 'index', 'middle')
CN = {'left': '左手', 'right': '右手', 'thumb': '拇指', 'index': '食指', 'middle': '中指'}


def hand_root(side):
    root = ET.parse(ASSETS / f'dex3_1_{side}.xml').getroot()
    for mesh in root.findall('asset/mesh'):
        mesh.set('file', str(ASSETS / mesh.get('file')))
    # Names shared by the original standalone hand assets need disambiguation.
    for element in root.iter():
        for key in ('name', 'site'):
            value = element.get(key)
            if value and not value.startswith(side + '_'):
                element.set(key, side + '_' + value)
    root.find(f'.//body[@name="{side}_hand_palm_link"]').set('pos', '0 0 0')
    return root


def build_case(side, finger, cross=False):
    root = hand_root('right' if cross else side)
    sides = ('right', 'left') if cross else (side,)
    if cross:
        left = hand_root('left')
        for section in ('asset', 'worldbody', 'actuator', 'sensor'):
            root.find(section).extend(left.find(section))
        palm = root.find('.//body[@name="left_hand_palm_link"]')
        palm.set('pos', '.313 .03 0')
        palm.set('quat', '0 0 1 0')
        ET.SubElement(palm, 'joint', name='press_stage', type='slide', axis='0 1 0',
                      range='-.04 .02', damping='5')
        ET.SubElement(root.find('actuator'), 'position', name='press_stage',
                      joint='press_stage', kp='100', kv='10', ctrlrange='-.04 .02')
    ET.SubElement(root, 'option', gravity='0 0 0', timestep=str(DT))
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth='900', offheight='600')
    ET.SubElement(visual, 'headlight', ambient='.6 .6 .6', diffuse='.8 .8 .8')
    # A fixed standalone palm is welded into the world. MuJoCo's normal
    # parent/child filter exempts the world; restore the adjacent-body exclusions
    # present when this same palm is mounted on the moving G1 wrist.
    contact = ET.SubElement(root, 'contact')
    for hand in sides:
        for part in ('thumb_0', 'index_0', 'middle_0'):
            ET.SubElement(contact, 'exclude', body1=f'{hand}_hand_palm_link',
                          body2=f'{hand}_hand_{part}_link')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    opened = np.zeros(model.nq)

    def qadr(hand, part):
        return int(model.jnt_qposadr[model.joint(f'{hand}_hand_{part}_joint').id])

    if cross:
        other = 'middle' if finger == 'index' else 'index'
        pair = [('right', finger), ('left', other)]
        # Park the unused fingers away from the test pair without changing masks.
        for hand, inactive, sign in [('right', other, 1), ('left', finger, -1)]:
            opened[qadr(hand, inactive + '_0')] = sign * 1.4
            opened[qadr(hand, inactive + '_1')] = sign * 1.5
        closed = opened.copy()
        closed[model.jnt_qposadr[model.joint('press_stage').id]] = -.028
    else:
        pair = [(side, 'thumb'), (side, finger)]
        sign = -1 if side == 'left' else 1
        opened[qadr(side, 'thumb_0')] = -.556 if finger == 'index' else .556
        opened[qadr(side, 'thumb_1')] = sign * (-.641 + .005 + .15)
        opened[qadr(side, finger + '_0')] = sign * 1.569
        closed = opened.copy()
        closed[qadr(side, 'thumb_1')] -= sign * .15
    for target in (opened, closed):
        for j in range(model.njnt):
            if model.jnt_limited[j]:
                assert model.jnt_range[j, 0] <= target[model.jnt_qposadr[j]] <= model.jnt_range[j, 1]
    return root, model, opened, closed, pair


class PairCheck:
    def __init__(self, model, data, pair):
        self.model, self.data, self.pair = model, data, pair
        self.sampler = SimTaxels(model, data)
        self.geoms = []
        self.indices = []
        for side, finger in pair:
            link = finger + ('_2' if finger == 'thumb' else '_1')
            self.geoms.append(model.geom(f'{side}_hand_{link}_link_collision_0').id)
            first = (33 if side == 'right' else 0) + 24 + 3 * FINGERS.index(finger)
            self.indices.append(np.arange(first, first + 3))
        self.off_pair = np.ones(66, dtype=bool)
        self.off_pair[np.concatenate(self.indices)] = False

    def sample(self):
        expected, count = 0., 0
        wrench = np.zeros(6)
        for ci, contact in enumerate(self.data.contact):
            if contact.efc_address >= 0 and set(contact.geom) == set(self.geoms):
                mujoco.mj_contactForce(self.model, self.data, ci, wrench)
                expected += max(0., float(wrench[0]))
                count += 1
        force, valid = self.sampler.sample()
        measured = np.array([force[ix].sum() for ix in self.indices])
        assert valid[np.concatenate(self.indices)].all()
        np.testing.assert_allclose(measured, expected, rtol=1e-8, atol=1e-9)
        assert np.max(force[self.off_pair]) < 1e-9, ('unrelated taxel active', force)
        assert np.max(self.sampler.last_unmapped_force_N) < 1e-9
        return expected, measured, count, force


def low_force_checks(model, opened, closed, pair):
    """Imposed poses + native constraint solve, separate from dynamic trials.

    These loads test the readout at specified small forces. They are not an
    estimate of a real sensor's noise floor or a dynamics/controller benchmark.
    """
    data = mujoco.MjData(model)
    check = PairCheck(model, data, pair)

    def load(alpha):
        mujoco.mj_resetData(model, data)
        data.qpos[:] = opened + alpha * (closed - opened)
        mujoco.mj_forward(model, data)
        return check.sample()[0]

    assert load(0) == 0
    assert load(1) > .5
    result = []
    for target in (.01, .05, .1, .25, .5):
        alpha = brentq(lambda a: load(a) - target, 0., 1., xtol=1e-13)
        load(alpha)
        actual, measured, count, force = check.sample()
        np.testing.assert_allclose(actual, target, atol=1e-6, rtol=1e-5)
        result.append(dict(target_N=target, contact_N=actual, taxel_sums_N=measured.tolist(),
                           active_taxel_indices=np.flatnonzero(force > 1e-9).tolist(),
                           pose_fraction=alpha, contact_count=count))
    assert load(0) == 0
    return result


def approach(t):
    if t < .5:
        return 0.
    if t < 4.5:
        return min(1., (t - .5) / 2.)
    return max(0., 1. - (t - 4.5) / 1.5)


def phase(t):
    if t < .5:
        return '准备：无接触'
    if t < 2.5:
        return '缓慢靠近'
    if t < 4.5:
        return '保持轻压'
    if t < 6.:
        return '松开'
    return '检查归零'


class Movie:
    def __init__(self, output):
        self.container = av.open(str(output / 'mutual_touch.mp4'), 'w')
        self.stream = self.container.add_stream('libx264', rate=FPS)
        self.stream.width, self.stream.height = 1280, 720
        self.stream.pix_fmt = 'yuv420p'
        self.stream.options = {'crf': '19', 'preset': 'fast'}
        self.count = 0
        font = '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
        self.fonts = {size: ImageFont.truetype(font, size) for size in (16, 18, 22, 28)}

    def frame(self, renderer, camera, display, case_no, pair, records):
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        renderer.update_scene(display.data, camera=camera, scene_option=option)
        display.scene(renderer.scene)
        frame = Image.new('RGB', (1280, 720), (17, 23, 34))
        frame.paste(Image.fromarray(renderer.render()), (0, 80))
        frame.paste(Image.fromarray(display.panel()), (650, 82))
        draw = ImageDraw.Draw(frame)
        def text(pos, value, size=18, fill=(221, 231, 244)):
            draw.text(pos, value, font=self.fonts[size], fill=fill)
        labels = [CN[s] + CN[f] for s, f in pair]
        t = records[-1][0]
        text((22, 10), f'{case_no + 1}/6    {labels[0]} ↔ {labels[1]}', 28)
        text((22, 48), f'MuJoCo Dex3-1 实际网格接触   |   {phase(t)}   |   {t:.2f} s', 18)
        text((654, 386), '接触双方的阵列合力与物理接触力', 22)
        values = np.asarray(records)
        colors = [(190, 199, 214), (74, 211, 232), (255, 183, 80)]
        for row, (label, color) in enumerate(zip(['物理接触', *labels], colors)):
            y = 427 + row * 53
            force = values[-1, row + 1]
            text((654, y), f'{label}: {force:.4f} N', 18, color)
            draw.line([(888, y+32), (1255, y+32)], fill=(58, 68, 87))
            points = [(int(888 + r[0] / DURATION * 367), int(y+32-min(1.6, r[row+1])/1.6*36))
                      for r in records]
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
        text((653, 599), '曲线：0–7 秒，纵轴 0–1.6 N；三条曲线应一致', 16)
        text((653, 632), '双方同步响应；其余手指保持零；脱离后归零', 18)
        note = ('跨手测试：左手底座沿导轨靠近，手指关节保持姿态'
                if pair[0][0] != pair[1][0] else '同手测试：电机 PD 控制拇指靠近，保留指间碰撞')
        text((22, 679), note + '。仿真读数，非真机标定。', 16)
        rgb = np.asarray(frame)
        vf = av.VideoFrame.from_ndarray(rgb, format='rgb24')
        vf.pts = self.count
        for packet in self.stream.encode(vf):
            self.container.mux(packet)
        self.count += 1
        return frame

    def close(self):
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()


def dynamic_trial(model, opened, closed, pair, movie, case_no, directory):
    data = mujoco.MjData(model)
    data.qpos[:] = opened
    mujoco.mj_forward(model, data)
    check = PairCheck(model, data, pair)
    cross = pair[0][0] != pair[1][0]
    hand_count = model.nu - int(cross)
    joint_ids = model.actuator_trnid[:hand_count, 0]
    qi, vi = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    stage_qi = model.jnt_qposadr[model.joint('press_stage').id] if cross else None
    renderer = mujoco.Renderer(model, height=590, width=640)
    display = TactileDisplay(model, data, scale=1.)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [.156, .015, 0] if cross else [.085, .040, 0]
    camera.distance = .49 if cross else .29
    camera.azimuth = 230 if cross or pair[0][0] == 'right' else 130
    camera.elevation = -50 if cross else -30
    records, all_taxels = [], []
    try:
        for step in range(round(DURATION / DT)):
            t = step * DT
            target = opened + approach(t) * (closed - opened)
            data.ctrl[:hand_count] = np.clip(2 * (target[qi] - data.qpos[qi]) - .15 * data.qvel[vi],
                                           model.actuator_ctrlrange[:hand_count, 0],
                                           model.actuator_ctrlrange[:hand_count, 1])
            if cross:
                data.ctrl[-1] = target[stage_qi]
            mujoco.mj_step(model, data)
            actual, measured, count, forces = check.sample()
            records.append([t, actual, *measured.tolist(), count])
            all_taxels.append(forces)
            if step % round(1 / FPS / DT) == 0:
                preview = movie.frame(renderer, camera, display, case_no, pair, records[::20])
                if step in (0, 1750 // 20 * 20, 3400):
                    preview.save(directory / f'frame_{step:04d}.png')
    finally:
        renderer.close()
    values = np.asarray(records)
    pressed = values[:, 1] > 1e-8
    assert pressed.any()
    assert not values[:250, 1:4].any()
    assert not values[-250:, 1:4].any()
    np.testing.assert_array_equal(values[:, 1:2] > 1e-8, values[:, 2:3] > 1e-8)
    np.testing.assert_array_equal(values[:, 1:2] > 1e-8, values[:, 3:4] > 1e-8)
    np.savez_compressed(directory / 'taxels.npz', time_s=values[:, 0], normal_force_N=all_taxels)
    with (directory / 'forces.csv').open('w', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['physics_sample_time_s', 'contact_N', 'finger_A_taxels_N', 'finger_B_taxels_N', 'contact_count'])
        writer.writerows(records)
    return dict(physics_steps=len(records), minimum_observed_positive_dynamic_N=float(values[pressed, 1].min()),
                maximum_dynamic_N=float(values[:, 1].max()),
                max_contact_vs_taxels_error_N=float(np.max(abs(values[:, 2:4] - values[:, 1:2]))),
                first_contact_s=float(values[pressed, 0][0]), last_contact_s=float(values[pressed, 0][-1]),
                additional_tactile_delay_steps=0, unrelated_taxels_max_N=0.,
                final_half_second_zero=True, unmapped_force_max_N=0.)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    scenarios = [(s, f, False) for s in ('left', 'right') for f in ('index', 'middle')]
    scenarios += [('right', f, True) for f in ('index', 'middle')]
    report = dict(layout_id=load_layout()['layout_id'], mujoco_version=mujoco.__version__,
                  timestep_s=DT, video_fps=FPS, cases=[],
                  scope='MuJoCo isolated hand fixtures, no hardware or running teleoperation control',
                  kinematic_limit='Same-hand index and middle cannot adduct: parallel hinge axes, 57 mm plane spacing; tested across hands instead',
                  fixture='Original hand meshes, masses, joints and motors. Zero gravity, fixed palms with adjacent-body exclusions. Cross-hand tests add a driven palm slide.',
                  low_force_method='Static imposed joint poses and native mj_forward constraint forces; minimum tested 0.01 N, not a hardware sensitivity/noise-floor measurement',
                  dynamic_method='mj_step with torque-limited PD hand motors, plus a position-controlled palm slide for cross-hand trials',
                  timestamp_note='CSV/NPZ time denotes the force-solve step before integration; rendered every 20 steps, video time = case offset + sample time',
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    movie = Movie(args.output_dir)
    try:
        for number, (side, finger, cross) in enumerate(scenarios):
            root, model, opened, closed, pair = build_case(side, finger, cross)
            name = ('cross_' if cross else '') + '__'.join(f'{s}_{f}' for s, f in pair)
            directory = args.output_dir / name
            directory.mkdir()
            ET.ElementTree(root).write(directory / 'model.xml', encoding='utf-8', xml_declaration=True)
            case = dict(name=name, pair=pair, video_start_s=number*DURATION, video_end_s=(number+1)*DURATION,
                        qpos_open=opened.tolist(), qpos_target_closed=closed.tolist(),
                        qpos_joint_names=[model.joint(j).name for j in range(model.njnt)],
                        static_low_force_checks=low_force_checks(model, opened, closed, pair))
            case['dynamic'] = dynamic_trial(model, opened, closed, pair, movie, number, directory)
            case['status'] = 'passed'
            report['cases'].append(case)
            print(json.dumps({'case': name, **case['dynamic']}, ensure_ascii=False), flush=True)
    finally:
        movie.close()
    # Decode every frame, including PTS, before calling the movie successful.
    with av.open(str(args.output_dir / 'mutual_touch.mp4')) as container:
        decoded = 0
        for decoded, frame in enumerate(container.decode(video=0), 1):
            assert (frame.width, frame.height) == (1280, 720)
            assert abs(float(frame.pts * frame.time_base) - (decoded-1)/FPS) < 1e-8
    assert decoded == round(len(scenarios) * DURATION * FPS) == movie.count
    report.update(status='passed', dynamic_steps=round(len(scenarios)*DURATION/DT),
                  static_press_checks=sum(len(c['static_low_force_checks']) for c in report['cases']),
                  video_frames=decoded, video_duration_s=decoded/FPS, video_all_frames_decoded=True)
    (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'cases'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
