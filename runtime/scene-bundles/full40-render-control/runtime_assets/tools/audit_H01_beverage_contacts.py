"""Audit retained H01 poses and recorded contact evidence; never step physics."""
from pathlib import Path
from collections import defaultdict
import json
import time
import sys

import numpy as np
import mujoco

sys.path.insert(0, '/home/wbc/projects/humanoidbench')
from humanoidbench.env import SceneEnv
from g1_humanoidbench_tasks import configure
from g1_humanoidbench_camera_mounts import attach_camera_mounts
from g1_scene_appearance import apply_mujoco
from g1_scene_recording import model_fingerprint, decode_scene_snapshot
from g1_humanoidbench_bridge import decode_state

HERE = Path(__file__).resolve().parent
ROOT = HERE / 'datasets/H01_box_lift_server_clean'
OUTPUT = HERE / 'beverage-contact-audit'


def run():
    OUTPUT.mkdir(exist_ok=True)
    sources = [json.loads(line) for line in (ROOT/'meta/episode_sources.jsonl').read_text().splitlines()]
    fps = json.loads((ROOT/'meta/info.json').read_text())['fps']
    results = []
    started = time.monotonic()
    with SceneEnv('reference_apartment', robot=True, task='H01') as env:
        configure(env)
        attach_camera_mounts(env, appearance_profile='original')
        apply_mujoco(env, 'original')
        fingerprint = model_fingerprint(env.model)
        for batch in {row['batch'] for row in sources}:
            manifest = json.loads((ROOT/batch/'meta/scene_recording/source.json').read_text())
            if fingerprint != manifest['model_fingerprint']:
                raise ValueError('Reconstructed analysis model does not match capture: ' + batch)
        m, d = env.model, env.data
        original_contype = m.geom_contype.copy()
        original_conaffinity = m.geom_conaffinity.copy()
        bottle = m.body('H_bottle').id
        group = np.zeros(m.ngeom, dtype=np.int8)
        body_names = [m.body(i).name or '' for i in range(m.nbody)]
        for geom in range(m.ngeom):
            if not (m.geom_contype[geom] or m.geom_conaffinity[geom]):
                continue
            body = int(m.geom_bodyid[geom])
            ancestry = []
            while body:
                ancestry.append(body_names[body]); body = int(m.body_parentid[body])
            if 'H_bottle' in ancestry:
                group[geom] = 1
            elif any(name.startswith('g1_') for name in ancestry):
                group[geom] = 2
            elif 'H_carton' in ancestry:
                group[geom] = 3
        # Restrict broadphase candidates to bottle versus robot/box. This changes
        # only analysis collision filtering after validating original topology.
        # No dynamics integration or source model/config changes are performed.
        m.geom_contype[:] = np.where(group == 1, 1, np.where(group >= 2, 2, 0))
        m.geom_conaffinity[:] = np.where(group == 1, 2, np.where(group >= 2, 1, 0))
        print('MODEL VERIFIED', fingerprint, 'bottle geoms', int(np.sum(group == 1)),
              'bottle joints', int(m.body_jntnum[bottle]), flush=True)
        for source in sources:
            episode = source['episode_index']
            intervals = []
            near_frames = []
            all_contacts = []
            first_time = last_time = None
            initial_bottle = None
            max_displacement = 0.
            frames = 0
            for line in (ROOT/'scene_state'/f'episode_{episode:06d}.jsonl').open():
                row = json.loads(line); snapshot = row['snapshot']
                decode_state(decode_scene_snapshot(snapshot), env)
                if first_time is None:
                    first_time = float(d.time)
                last_time = float(d.time)
                mujoco.mj_kinematics(m, d)
                mujoco.mj_collision(m, d)
                if initial_bottle is None:
                    initial_bottle = d.xpos[bottle].copy()
                max_displacement = max(max_displacement, float(np.linalg.norm(d.xpos[bottle]-initial_bottle)))
                touching = []
                for contact in d.contact:
                    a, b = int(contact.geom1), int(contact.geom2)
                    if not ((int(original_contype[a]) & int(original_conaffinity[b]))
                            or (int(original_contype[b]) & int(original_conaffinity[a]))):
                        continue
                    if group[a] == 1 and group[b] in (2, 3):
                        other = b
                    elif group[b] == 1 and group[a] in (2, 3):
                        other = a
                    else:
                        continue
                    event = dict(frame_index=row['frame_index'], video_time_s=row['frame_index']/fps,
                        sim_time_s=float(d.time), other_body=body_names[int(m.geom_bodyid[other])],
                        other_geom=m.geom(other).name, separation_m=float(contact.dist))
                    if contact.dist <= 0.:
                        touching.append(event)
                    else:
                        near_frames.append(event)
                if touching:
                    all_contacts.extend(touching)
                    frame = row['frame_index']
                    if intervals and frame == intervals[-1]['last_frame'] + 1:
                        current = intervals[-1]
                        current['last_frame'] = frame
                        current['last_video_time_s'] = frame/fps
                        current['last_sim_time_s'] = float(d.time)
                        current['bodies'] = sorted(set(current['bodies']) | {v['other_body'] for v in touching})
                        current['min_separation_m'] = min(current['min_separation_m'], *(v['separation_m'] for v in touching))
                    else:
                        intervals.append(dict(first_frame=frame, last_frame=frame,
                            first_video_time_s=frame/fps, last_video_time_s=frame/fps,
                            first_sim_time_s=float(d.time), last_sim_time_s=float(d.time),
                            bodies=sorted({v['other_body'] for v in touching}),
                            min_separation_m=min(v['separation_m'] for v in touching)))
                frames += 1
            recorded = []
            trace = ROOT/'meta/motion_quality/episodes'/f'{episode:06d}'/'trace.jsonl'
            if trace.exists():
                for line in trace.open():
                    if 'H_bottle' not in line:
                        continue
                    value = json.loads(line)
                    if value.get('type') != 'context':
                        continue
                    value = value['value']
                    evidence = value.get('metrics', {}).get('largest_unexpected_contact')
                    stamp = value.get('sim_time')
                    if (evidence and evidence.get('other_body') == 'H_bottle'
                            and first_time <= stamp <= last_time):
                        recorded.append(dict(sim_time_s=stamp, **evidence))
            result = dict(**source, frames=frames, saved_sim_range_s=[first_time,last_time],
                contact_intervals=intervals, penetrating_contact_frames=len({r['frame_index'] for r in all_contacts}),
                bodies=sorted({r['other_body'] for r in all_contacts}),
                min_separation_m=min((r['separation_m'] for r in all_contacts), default=None),
                margin_only_frames=len({r['frame_index'] for r in near_frames}),
                recorded_force_events=recorded, score_trace_available=trace.exists(),
                max_bottle_displacement_m=max_displacement)
            results.append(result)
            print(f'{episode:06d}: touching_frames={result["penetrating_contact_frames"]}, '
                  f'recorded_events={len(recorded)}, bodies={result["bodies"]}; '
                  f'elapsed={time.monotonic()-started:.1f}s', flush=True)
            report = dict(schema_version=1, dataset=str(ROOT), audited_episodes=len(results),
                total_episodes=len(sources), model_fingerprint=fingerprint,
                rule='saved poses reconstructed with mj_kinematics + mj_collision; bottle vs robot/carton; separation <= 0 m',
                limitations='Saved poses are 50 Hz samples; may miss brief contacts. Recorded force evidence is independently preserved. No physics stepping.',
                bottle_dynamic=bool(m.body_jntnum[bottle]), results=results)
            temp = OUTPUT/'report.tmp'
            temp.write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
            temp.replace(OUTPUT/'report.json')
    print('AUDIT COMPLETE', len(results), 'episodes', flush=True)


if __name__ == '__main__':
    run()
