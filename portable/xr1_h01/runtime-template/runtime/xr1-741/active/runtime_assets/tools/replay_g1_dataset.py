"""Render recorded G1 joint states to MP4, with an explicitly fixed base position.

Run with the RoboCasa Python environment; no running simulator or SONIC is needed.
"""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

HERE = Path(__file__).resolve().parent


def load_episode(dataset, metadata, episode, max_frames=None):
    import pyarrow.parquet as pq

    path = dataset / metadata['data_path'].format(
        episode_chunk=episode // metadata['chunks_size'], episode_index=episode)
    columns = ['observation.state', 'observation.root_orientation', 'frame_index', 'timestamp']
    table = pq.read_table(path, columns=columns)
    if max_frames is not None:
        table = table.slice(0, max_frames)
    rows = table.to_pydict()
    if not table.num_rows:
        raise ValueError(f'No recorded frames in {path}')
    joints = np.asarray(rows['observation.state'], dtype=float)
    quaternions = np.asarray(rows['observation.root_orientation'], dtype=float)
    names = metadata['features']['observation.state']['names']
    if joints.shape != (table.num_rows, len(names)) or quaternions.shape != (table.num_rows, 4):
        raise ValueError('Joint or root orientation dimensions do not match the dataset schema')
    if not np.isfinite(joints).all() or not np.isfinite(quaternions).all():
        raise ValueError('Nonfinite recorded joint state or root orientation')
    norms = np.linalg.norm(quaternions, axis=1)
    if np.any(norms < 1e-8):
        raise ValueError('Recorded root orientation contains a zero quaternion')
    quaternions /= norms[:, None]
    np.testing.assert_array_equal(rows['frame_index'], np.arange(table.num_rows))
    np.testing.assert_allclose(rows['timestamp'], np.arange(table.num_rows) / metadata['fps'], atol=1e-4)
    return path, joints, quaternions


def build_model(width, height, names):
    import mujoco
    from robosuite.robots import ROBOT_CLASS_MAPPING
    from robosuite.controllers import load_composite_controller_config

    robot = ROBOT_CLASS_MAPPING['G1Dex3'](robot_type='G1Dex3',
        composite_controller_config=load_composite_controller_config(robot='G1Dex3'))
    robot.load_model()
    xml = robot.robot_model.root
    visual = xml.find('visual')
    if visual is None:
        visual = ET.SubElement(xml, 'visual')
    settings = visual.find('global')
    if settings is None:
        settings = ET.SubElement(visual, 'global')
    settings.set('offwidth', str(width)); settings.set('offheight', str(height))
    headlight = visual.find('headlight')
    if headlight is None:
        headlight = ET.SubElement(visual, 'headlight')
    headlight.attrib.update(ambient='.45 .45 .45', diffuse='.7 .7 .7', specular='.2 .2 .2')
    ET.SubElement(robot.robot_model.asset, 'texture', name='replay_grid', type='2d', builtin='checker',
                  rgb1='.22 .25 .29', rgb2='.3 .33 .37', width='512', height='512')
    ET.SubElement(robot.robot_model.asset, 'material', name='replay_floor', texture='replay_grid',
                  texrepeat='12 12', texuniform='true', reflectance='.05')
    world = robot.robot_model.worldbody
    ET.SubElement(world, 'geom', name='replay_floor', type='plane', pos='0 0 -.12', size='5 5 .1',
                  material='replay_floor', group='1', contype='0', conaffinity='0')
    ET.SubElement(world, 'light', name='replay_light', pos='2 -1 3', dir='-1 .5 -1.5',
                  diffuse='.8 .8 .8', directional='true')
    model = mujoco.MjModel.from_xml_string(robot.robot_model.get_xml())
    qpos_indices = []
    mapped = {}
    for name in names:
        matches = [i for i in range(model.njnt)
                   if model.joint(i).name == name or model.joint(i).name.endswith('_' + name)]
        if len(matches) != 1 or model.jnt_type[matches[0]] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f'Expected one G1 hinge joint for {name}, got {matches}')
        qpos_indices.append(int(model.jnt_qposadr[matches[0]]))
        mapped[name] = model.joint(matches[0]).name
    if len(set(qpos_indices)) != len(names):
        raise ValueError('Joint mapping is not one-to-one')
    free_joints = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
    if len(free_joints) != 1:
        raise ValueError(f'Expected one floating root, got {free_joints}')
    return model, np.asarray(qpos_indices), int(model.jnt_qposadr[free_joints[0]]), mapped


def render_episode(dataset, metadata, episode, out, model, qids, root, mapped, args):
    import av
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    source, joints, quaternions = load_episode(dataset, metadata, episode, args.max_frames)
    destination = out / f'episode_{episode:06d}_pose.mp4'
    if destination.exists():
        raise FileExistsError(f'Output exists: {destination}; choose another --output-dir')
    partial = destination.with_suffix('.partial.mp4')
    if partial.exists():
        raise FileExistsError(f'Incomplete output exists: {partial}; choose another --output-dir')
    fps = float(metadata['fps'])
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.lookat[:] = [0., 0., .73]
    camera.distance = 2.55; camera.elevation = -12
    w, x, y, z = quaternions[0]
    camera.azimuth = np.degrees(np.arctan2(2*(w*z+x*y), 1-2*(y*y+z*z))) + 35
    option = mujoco.MjvOption(); option.geomgroup[0] = 0
    option.sitegroup[:] = 0
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)
    font_path = Path('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default()
    keyframes = {0: 'first', len(joints)//2: 'middle', len(joints)-1: 'last'}
    max_assignment_error = 0.
    try:
        with av.open(str(partial), 'w') as container:
            stream = container.add_stream('libx264', rate=Fraction(str(fps)).limit_denominator(1000))
            stream.width = args.width; stream.height = args.height; stream.pix_fmt = 'yuv420p'
            stream.options = {'crf': '19', 'preset': 'fast'}
            for index, (q, quat) in enumerate(zip(joints, quaternions)):
                data.qpos[qids] = q
                data.qpos[root:root+3] = [0., 0., args.base_height]
                data.qpos[root+3:root+7] = quat
                data.time = index / fps
                # Reconstruct kinematics only: never integrate, clip or apply controls.
                mujoco.mj_forward(model, data)
                max_assignment_error = max(max_assignment_error, float(np.max(np.abs(data.qpos[qids]-q))))
                renderer.update_scene(data, camera=camera, scene_option=option)
                frame = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(frame)
                draw.rectangle((0, 0, args.width, 76), fill=(18, 22, 28))
                draw.text((18, 10), f'G1 pose replay | episode {episode:06d} | frame {index} | {index/fps:.2f} s',
                          font=font, fill=(240, 243, 246))
                draw.text((18, 42), 'Fixed base position: world translation was not recorded',
                          font=font, fill=(255, 199, 104))
                if index in keyframes:
                    frame.save(out / f'episode_{episode:06d}_{keyframes[index]}.png')
                encoded = av.VideoFrame.from_ndarray(np.asarray(frame), format='rgb24')
                for packet in stream.encode(encoded):
                    container.mux(packet)
                if index % 250 == 0:
                    print(f'Episode {episode:06d}: {index}/{len(joints)} frames', flush=True)
            for packet in stream.encode():
                container.mux(packet)
    finally:
        renderer.close()
    partial.replace(destination)
    report = dict(source_dataset=str(dataset), source_parquet=str(source), video=str(destination),
                  episode_index=episode, frame_count=len(joints), fps=fps, duration_s=len(joints)/fps,
                  joint_source='observation.state', quaternion_source='observation.root_orientation',
                  quaternion_order='wxyz', fixed_base_position_m=[0., 0., args.base_height],
                  root_translation_recorded=False, kitchen_and_objects_reconstructed=False,
                  physics_stepped=False, max_joint_assignment_error_rad=max_assignment_error,
                  joint_mapping=mapped)
    (out/f'episode_{episode:06d}_replay.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Saved {destination} ({len(joints)} frames, {len(joints)/fps:.2f} s)', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('--episode', type=int, help='Only render this episode; default: all saved episodes')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--max-frames', type=int, help='Limit each episode for a quick preview')
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--base-height', type=float, default=.8, help='Assumed pelvis height, metres')
    args = parser.parse_args()
    if args.width < 320 or args.height < 240 or args.width % 2 or args.height % 2:
        parser.error('Video dimensions must be even and at least 320x240')
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error('--max-frames must be positive')
    os.environ.setdefault('MUJOCO_GL', 'egl')
    if os.environ['MUJOCO_GL'] in ('egl', 'osmesa'):
        os.environ.setdefault('PYOPENGL_PLATFORM', os.environ['MUJOCO_GL'])
    os.environ.setdefault('NUMBA_CACHE_DIR', '/tmp/robocasa-replay-numba')
    sys.path.insert(0, str(HERE.parent/'robosuite'))
    dataset = args.dataset.resolve()
    metadata = json.loads((dataset/'meta/info.json').read_text())
    episodes = [args.episode] if args.episode is not None else list(range(metadata['total_episodes']))
    if any(i < 0 or i >= metadata['total_episodes'] for i in episodes):
        parser.error('--episode is outside this dataset')
    out = (args.output_dir or HERE/'replays'/dataset.name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model, qids, root, mapped = build_model(args.width, args.height, metadata['features']['observation.state']['names'])
    for episode in episodes:
        render_episode(dataset, metadata, episode, out, model, qids, root, mapped, args)


if __name__ == '__main__':
    main()
