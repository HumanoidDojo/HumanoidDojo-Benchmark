"""Verify benchmark links with the real dataset writer, without hardware."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

from g1_sonic_data_exporter import ROOT, collector_class, extended_schema
from g1_benchmark_results import atomic_json


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(ROOT))
    import gear_sonic.scripts.run_data_exporter as native
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message
    import pyarrow.parquet as pq
    model = native.get_g1_robot_model()
    features, modality = extended_schema(native, model, 2, no_images=True)
    exporter = native.Gr00tDataExporter.create(save_root=output/'dataset', fps=50,
        features=features, modality_config=modality, task='A05 association test', script_config={})
    collector = collector_class(native)(camera_host='127.0.0.1', camera_port=17055,
        data_exporter=exporter, robot_model=model, frequency=50, sonic_data_zmq_port=17056,
        state_zmq_port=17057, tactile_endpoint='tcp://127.0.0.1:17058',
        tactile_source='mujoco_contact', no_images=True, sensor_capacity=2)
    frame = 0
    benchmark = {}

    def status(state='running', **updates):
        benchmark.update(updates)
        collector._simulation_status(dict(simulation_epoch=benchmark['attempt_id'],
            simulation_state=state, source_unix_s=time.time(), teleop_required=True,
            benchmark=dict(benchmark)))

    def attempt(number):
        benchmark.clear()
        benchmark.update(run_id='association-test', attempt_id=f'{number:06d}',
            status='RUNNING', elapsed_sim_s=3., result_path=str(output/f'result-{number}.json'))
        status()

    def toggle():
        collector._manager_toggle_dc = True
        collector._check_recording_commands()

    def record():
        nonlocal frame
        frame += 1
        now = time.time()
        collector.latest_proprio_msg = {k:np.full(n, .1) for k,n in (
            ('body_q',29), ('left_hand_q',7), ('right_hand_q',7),
            ('last_action',29), ('last_left_hand_action',7), ('last_right_hand_action',7))}
        collector.state_receive_time = now
        collector.state_receive_monotonic = time.monotonic()
        collector.packets.clear()
        collector.packets.append(dict(version=1, source='mujoco_contact', source_unix_s=now,
            sequence=frame, sim_time_s=frame*.02, force_world_N=[0.]*48,
            normal_force_N=[0.]*16, contact_count=[0]*16))
        collector._handle_manager_state(pack_pose_message(
            {'stream_mode':np.array([1],dtype='i4')}, topic='manager_state'))
        collector._handle_pose_message(pack_pose_message(dict(
            smpl_joints=np.full((1,24,3),.2,dtype='f4'), smpl_pose=np.full((1,21,3),.1,dtype='f4'),
            body_quat_w=np.array([[1,0,0,0]],dtype='f4'), joint_pos=np.ones((1,29),dtype='f4'),
            frame_index=np.array([frame],dtype='i8'), left_hand_joints=np.ones(7,dtype='f4'),
            right_hand_joints=np.ones(7,dtype='f4'))))
        if collector._episode_state.get_state() == collector._episode_state.IDLE:
            toggle()
        assert collector._add_data_frame()

    def link(index):
        return json.loads((exporter.root/f'meta/benchmark_episodes/episode_{index:06d}.json').read_text())

    try:
        attempt(1); record()
        status('pose_paused'); status(); record()
        status('failed', status='FAILED', reason='manual_reset')
        first = link(0)
        assert first['discarded'] and first['frame_count'] == 2
        assert first['benchmark_result']['reason'] == 'manual_reset'
        status('failed')  # Duplicate terminal metadata is idempotent.
        assert link(0) == first

        attempt(2); record(); toggle(); assert collector._add_data_frame()
        assert link(1)['benchmark_result'] is None
        status(status='SUCCEEDED', reason='completed')  # Late result, same simulation state.
        assert link(1)['benchmark_result']['status'] == 'SUCCEEDED'
        assert not link(1)['discarded']
        assert not link(1)['accepted_expert']

        attempt(3); record()
        # Terminal PUB packet is lost; the saved local result remains linkable.
        atomic_json(benchmark['result_path'], {**benchmark, 'status':'FAILED', 'reason':'timeout'})
        toggle(); assert collector._add_data_frame()
        assert link(2)['benchmark_result']['reason'] == 'timeout'
        assert link(2)['coverage'] == 'partial_or_unverified'
    finally:
        collector.save_and_cleanup()

    assert exporter.meta.total_episodes == 3
    for index, count in enumerate((2,1,1)):
        assert pq.read_table(exporter.root/f'data/chunk-000/episode_{index:06d}.parquet').num_rows == count
    report = dict(status='passed', native_parquet_writer=True, episodes=3,
        result_before_discard=True, duplicate_result_idempotent=True, late_result_updates_saved_episode=True,
        missed_terminal_reconciled_from_disk=True, Menu_preserves_episode=True,
        partial_recording_never_automatic_expert=True, no_hardware_started=True)
    atomic_json(output/'report.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    main(parser.parse_args().output_dir.resolve())
