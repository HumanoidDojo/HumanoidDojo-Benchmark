"""Real SONIC/LeRobot CPU exporter regression; synthetic states/RGB are labelled fixtures.

Run with SONIC .venv_data_collection. No policy, hardware, simulator, or renderer
is started. Native exporter writes genuine Parquet, then fixture MP4 files test
byte-preserving assembly and actual LeRobot RGB reading.
"""
import base64
import copy
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,'/home/wbc/Psi0/third_party/GR00T-WholeBodyControl')
from gear_sonic.data.exporter import Gr00tDataExporter
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from g1_deferred_dataset import (DeferredDatasetRecorder, DeferredDatasetError, SCENE_FEATURES,
                                 assemble_deferred_dataset, validate_raw_dataset, sha256)


def build_from_snapshots(input_path, output):
    """Build a genuine raw schema from externally captured CPU scene snapshots.

    Input JSON: {snapshots:[scene_snapshot,...], fps:50?}. The pose samples are
    real if supplied as real; actions in this fixture are explicitly zeros and
    it must never be labelled human/policy execution. No renderer is started.
    """
    payload=json.loads(Path(input_path).read_text());snapshots=payload['snapshots']
    cameras=('ego_view','left_wrist','right_wrist')
    vf={f'observation.images.{name}':{'dtype':'video','shape':(480,640,3),
        'names':['height','width','channel']} for name in cameras}
    vm={name:{'original_key':f'observation.images.{name}'} for name in cameras}
    features={'observation.state':{'dtype':'float64','shape':(3,),'names':None},
              'action.wbc':{'dtype':'float64','shape':(3,),'names':None},**copy.deepcopy(SCENE_FEATURES)}
    for name in ('camera',*cameras):features[f'observation.capture.{name}_capture_unix_s']={'dtype':'float64','shape':(1,),'names':None}
    exporter=Gr00tDataExporter.create(save_root=Path(output),fps=payload.get('fps',50),features=features,
        modality_config={'state':{},'action':{},'video':{},'annotation':{}},
        task='FIXTURE real scene poses; synthetic zero actions; not policy execution',script_config={'fixture':True})
    recorder=DeferredDatasetRecorder(exporter,expected_video_features=vf,expected_video_modality=vm,
                                     clock=lambda:snapshots[-1]['source_unix_s'])
    for index,snapshot in enumerate(snapshots):
        recorder.observe_packet({'scene_snapshot':snapshot})
        # Offline fixture construction checks identity/hash as production; its
        # clock follows each actual captured source timestamp.
        recorder.clock=lambda s=snapshot:s['source_unix_s']
        if not recorder.prepare(snapshot['epoch'],0,index):raise RuntimeError(recorder.rejections)
        exporter.add_frame({'observation.state':np.zeros(3),'action.wbc':np.zeros(3)})
    exporter.save_episode();recorder.close()
    print(json.dumps({'raw_dataset':str(output),'frames':len(snapshots),'fixture':True}))


def snapshot(path, sequence, stamp=1000.):
    meta={'epoch':'FIXTURE-epoch','sequence':sequence,'source_unix_s':stamp,'sim_time':sequence*.02,'status':'running'}
    encoded=json.dumps(meta).encode()
    raw=struct.pack('!I',len(encoded))+encoded+np.arange(10,dtype='<f8').tobytes()
    return dict(schema_version=1,**{k:meta[k] for k in ('epoch','sequence','source_unix_s','sim_time')},
                state_b64=base64.b64encode(raw).decode(),state_sha256=hashlib.sha256(raw).hexdigest(),
                layout_deleted=[],manifest_path=str(path),manifest_sha256=sha256(path))


def write_fixture_video(path,count):
    path.parent.mkdir(parents=True,exist_ok=True)
    with av.open(str(path),'w') as container:
        stream=container.add_stream('libx264',rate=50)
        stream.width=64;stream.height=48;stream.pix_fmt='yuv420p'
        for index in range(count):
            frame=av.VideoFrame.from_ndarray(np.full((48,64,3),index*30,dtype=np.uint8),format='rgb24')
            for packet in stream.encode(frame):container.mux(packet)
        for packet in stream.encode():container.mux(packet)


class DeferredNativeTest(unittest.TestCase):
    def test_native_collector_deferred_wiring(self):
        import gear_sonic.scripts.run_data_exporter as native
        from g1_sonic_data_exporter import collector_class, extended_schema
        model=native.get_g1_robot_model()
        with tempfile.TemporaryDirectory(prefix='deferred-collector-fixture-') as temp:
            root=Path(temp);source=root/'manifest.json';source.write_text('{"fixture":true}')
            features,modality=extended_schema(native,model,2,True,True,deferred=True)
            live,live_modality=extended_schema(native,model,2,False,True)
            vf={k:v for k,v in live.items() if v['dtype']=='video'}
            exporter=Gr00tDataExporter.create(save_root=root/'raw',fps=50,features=features,
                modality_config=modality,task='FIXTURE native collector CPU test',script_config={'fixture':True})
            keyboard=SimpleNamespace(read_msg=lambda:None,close=lambda:None)
            camera=SimpleNamespace(receive_message_nonblocking=lambda **kw:None,close=lambda:None)
            state=SimpleNamespace(get_msg=lambda **kw:None,close=lambda:None)
            with patch.object(native,'ZMQKeyboardSubscriber',return_value=keyboard), \
                 patch.object(native,'ComposedCameraClientSensor',return_value=camera), \
                 patch.object(native,'ZMQStateSubscriber',return_value=state), \
                 patch.object(native.time,'sleep',return_value=None):
                c=collector_class(native)(camera_host='127.0.0.1',camera_port=16955,
                    data_exporter=exporter,robot_model=model,frequency=50,sonic_data_zmq_port=16956,
                    state_zmq_port=16957,tactile_endpoint='tcp://127.0.0.1:16958',
                    tactile_source='mujoco_contact',no_images=True,sensor_capacity=2,camera_mode='deferred',
                    expected_video_features=vf,expected_video_modality=live_modality['video'],
                    deferred_render_policy='manual')
            def status(epoch='FIXTURE-epoch',state='running',mode='deferred',with_snapshot=True):
                s=snapshot(source,1,time.time())
                if epoch!=s['epoch']:
                    # Build matching encoded/outer identity for the new epoch.
                    meta={'epoch':epoch,'sequence':2,'source_unix_s':time.time(),'sim_time':.04,'status':'running'}
                    encoded=json.dumps(meta).encode();data=struct.pack('!I',len(encoded))+encoded+np.zeros(10,dtype='<f8').tobytes()
                    s.update(**{k:meta[k] for k in ('epoch','sequence','source_unix_s','sim_time')},
                        state_b64=base64.b64encode(data).decode(),state_sha256=hashlib.sha256(data).hexdigest())
                c._simulation_status(dict(simulation_epoch=epoch,simulation_state=state,camera_mode=mode,
                    source_unix_s=time.time(),teleop_required=False,**({'scene_snapshot':s} if with_snapshot else {})))
            def sensors():
                c.latest_proprio_msg={k:np.full(n,.1) for k,n in (('body_q',29),('left_hand_q',7),
                    ('right_hand_q',7),('last_action',29),('last_left_hand_action',7),('last_right_hand_action',7))}
                c.state_receive_time=time.time();c.state_receive_monotonic=time.monotonic()
            try:
                with patch('g1_scene_recording.load_manifest',return_value={'fixture':True,'camera_metadata':{}}):
                    status();sensors()
                    # IDLE must never call prepare or create a false quality gap.
                    with patch.object(c.deferred_dataset,'prepare',wraps=c.deferred_dataset.prepare) as prepare:
                        c._add_data_frame();self.assertEqual(prepare.call_count,0)
                    self.assertFalse(c.deferred_dataset.rejections)
                    c._episode_state.change_state();c.latency_annotations.begin(0)
                    c.latest_image_msg=None
                    self.assertTrue(c._add_data_frame())
                    self.assertEqual(exporter.episode_buffer['size'],1)
                    # Explicit save takes priority even when no further state exists.
                    c._episode_state.change_state();c.deferred_dataset.candidate=None
                    c.latest_proprio_msg=c.latest_image_msg=None
                    self.assertTrue(c._add_data_frame());self.assertEqual(exporter.meta.total_episodes,1)
                    self.assertEqual(exporter.meta.info['discarded_episode_indices'],[])
                    status();sensors();c._episode_state.change_state();c.latency_annotations.begin(1)
                    self.assertTrue(c._add_data_frame())
                    status(epoch='FIXTURE-reset-epoch',state='waiting')
                    self.assertEqual(exporter.meta.info['discarded_episode_indices'],[1])
                    self.assertFalse(c.deferred_episode_renderer.last_result['render_started'])
                    self.assertEqual(exporter.meta.total_episodes,2)
                    with self.assertRaisesRegex(ValueError,'Camera mode mismatch'):
                        status(mode='live',with_snapshot=False)
            finally:
                c.save_and_cleanup()

    def test_native_raw_assembly_and_real_loader(self):
        with tempfile.TemporaryDirectory(prefix='deferred-native-fixture-') as temp:
            root=Path(temp);raw=root/'FIXTURE_raw';staging=root/'FIXTURE_staging';final=root/'FIXTURE_rgb'
            source=root/'producer_manifest.json';source.write_text(json.dumps({'fixture':True,'camera_metadata':{}}))
            video_features={f'observation.images.{name}':{'dtype':'video','shape':(48,64,3),
                'names':['height','width','channel']} for name in ('ego_view','left_wrist','right_wrist')}
            modality_video={name:{'original_key':f'observation.images.{name}'} for name in ('ego_view','left_wrist','right_wrist')}
            features={'observation.state':{'dtype':'float64','shape':(3,),'names':None},
                      'action.wbc':{'dtype':'float64','shape':(3,),'names':None},**copy.deepcopy(SCENE_FEATURES)}
            for name in ('camera','ego_view','left_wrist','right_wrist'):
                features[f'observation.capture.{name}_capture_unix_s']={'dtype':'float64','shape':(1,),'names':None}
            modality={'state':{'state':{'start':0,'end':3,'original_key':'observation.state'}},
                      'action':{'wbc':{'start':0,'end':3,'original_key':'action.wbc'}},'video':{},'annotation':{}}
            exporter=Gr00tDataExporter.create(save_root=raw,fps=50,features=features,modality_config=modality,
                task='FIXTURE synthetic CPU regression',script_config={'fixture':True,
                    'dex3_tactile':{'no_images':True,'rgb_available':False,'camera_mode':'deferred'}})
            (raw/'meta/tactile.json').write_text(json.dumps({'no_images':True,'rgb_available':False,'camera_mode':'deferred'}))
            recorder=DeferredDatasetRecorder(exporter,expected_video_features=video_features,
                expected_video_modality=modality_video,clock=lambda:1000.01)
            with patch('g1_scene_recording.load_manifest',return_value={'fixture':True,'camera_metadata':{}}):
                # An unappended missing sample is a quality gap, not fabricated
                # RGB and not a reason to discard other renderable native rows.
                self.assertFalse(recorder.prepare('FIXTURE-epoch',0,0))
                for episode,sequences in ((0,[1,1,2]),(1,[3,4])):
                    for index,sequence in enumerate(sequences):
                        recorder.observe_packet({'scene_snapshot':snapshot(source,sequence)})
                        self.assertTrue(recorder.prepare('FIXTURE-epoch',episode,index))
                        exporter.add_frame({'observation.state':np.arange(3,dtype=float),
                                            'action.wbc':np.full(3,index,dtype=float)})
                    exporter.save_episode() if episode==0 else exporter.save_episode_as_discarded()
                recorder.close()
                metadata=json.loads((raw/'meta/deferred_render.json').read_text())
                info=json.loads((raw/'meta/info.json').read_text())
                self.assertEqual(metadata['status'],'pending');self.assertFalse(metadata['rgb_available'])
                self.assertFalse(metadata['quality_complete']);self.assertEqual(info['total_videos'],0)
                self.assertFalse(any(f['dtype']=='video' for f in info['features'].values()))
                self.assertEqual(metadata['episodes']['0']['duplicate_sequence_count'],1)
                self.assertFalse(metadata['episodes']['0']['quality_complete'])
                self.assertTrue(metadata['episodes']['1']['discarded'])
                validated=validate_raw_dataset(raw)
                self.assertEqual(validated['total_frames'],5)
                import pyarrow.parquet as pq
                table=pq.read_table(raw/'data/chunk-000/episode_000000.parquet')
                self.assertEqual(table['observation.capture.camera_capture_unix_s'][0].as_py(),1000.)
                raw_hashes={str(p.relative_to(raw)):sha256(p) for p in raw.rglob('*') if p.is_file()}
                report={'status':'complete','fps':50,'raw_info_sha256':sha256(raw/'meta/info.json'),'episodes':[]}
                for ep in validated['episodes']:
                    videos={}
                    for camera in modality_video:
                        rel=f"videos/chunk-000/observation.images.{camera}/episode_{ep['episode_index']:06d}.mp4"
                        write_fixture_video(staging/rel,ep['frame_count'])
                        videos[camera]={'path':rel,'sha256':sha256(staging/rel)}
                    report['episodes'].append({**ep,'videos':videos})
                (staging/'render_report.json').write_text(json.dumps(report))
                completed=assemble_deferred_dataset(raw,staging,final)
                self.assertEqual(len(completed['videos']),6);self.assertFalse(completed['mp4_reencoded'])
                self.assertEqual(json.loads((final/'meta/info.json').read_text())['total_videos'],6)
                self.assertTrue(json.loads((final/'meta/tactile.json').read_text())['rgb_available'])
                self.assertFalse(json.loads((final/'meta/tactile.json').read_text())['no_images'])
                self.assertEqual(json.loads((final/'meta/info.json').read_text())['script_config']['dex3_tactile']['scope'],'capture-time')
                self.assertTrue((final/'meta/scene_recording/render_report.json').exists())
                self.assertEqual(json.loads((final/'meta/info.json').read_text())['discarded_episode_indices'],[1])
                self.assertEqual(raw_hashes,{str(p.relative_to(raw)):sha256(p) for p in raw.rglob('*') if p.is_file()})
                for ep in validated['episodes']:
                    rel=f"data/chunk-000/episode_{ep['episode_index']:06d}.parquet"
                    self.assertEqual(sha256(raw/rel),sha256(final/rel))
                dataset=LeRobotDataset(repo_id='tmp/tmp_dataset',root=final,video_backend='pyav')
                row=dataset[0]
                self.assertEqual(tuple(row['observation.images.ego_view'].shape),(3,48,64))
                self.assertEqual(len(dataset),5)
                # Independent destination protection and sidecar tamper detect.
                with self.assertRaises(DeferredDatasetError):assemble_deferred_dataset(raw,staging,final)
                sidecar=raw/'scene_state/episode_000000.jsonl';original=sidecar.read_bytes()
                sidecar.write_bytes(original+b'\n')
                with self.assertRaises(DeferredDatasetError):validate_raw_dataset(raw)
                sidecar.write_bytes(original)
                # Broken frame count must not create a completed target.
                key='ego_view';path=report['episodes'][0]['videos'][key]['path']
                write_fixture_video(staging/path,1)
                with self.assertRaises(DeferredDatasetError):assemble_deferred_dataset(raw,staging,root/'BROKEN_rgb')
                self.assertFalse((root/'BROKEN_rgb').exists())


if __name__=='__main__':
    if '--build-from-json' in sys.argv:
        import argparse
        parser=argparse.ArgumentParser()
        parser.add_argument('--build-from-json',type=Path,required=True)
        parser.add_argument('--output-dir',type=Path,required=True)
        args=parser.parse_args();build_from_snapshots(args.build_from_json,args.output_dir)
    else:
        run=unittest.main(exit=False)
        destination=HERE/'camera-latency-diagnostics/deferred-render/native_cpu_validation.json'
        destination.parent.mkdir(parents=True,exist_ok=True)
        destination.write_text(json.dumps({'kind':'native_deferred_exporter_cpu_fixture',
            'tests_run':run.result.testsRun,'all_passed':run.result.wasSuccessful(),
            'hardware_policy_or_actual_scene_render_tested':False,
            'checks':['native collector appends without image messages','prepare only while RECORDING',
                'explicit save succeeds without a fresh scene packet','reset discards undecided capture without rendering',
                'mode mismatch raises an explicit failure','native exporter raw schema has no RGB features',
                'scene source timestamps and duplicate-sequence flags preserved','missing unappended sample remains explicit quality gap',
                'native raw sidecar and parquet seal validation','six MP4 byte-copy assembly without reencoding',
                'actual LeRobotDataset RGB item read','raw file hashes unchanged','RGB availability and capture-time configuration scoped',
                'render report copied as provenance','sidecar tamper/incorrect video frames/existing destination rejected'],
            'source_sha256':{n:sha256(HERE/n) for n in ('g1_deferred_dataset.py','g1_sonic_data_exporter.py','check_g1_deferred_dataset.py')}},indent=2)+'\n')
        raise SystemExit(not run.result.wasSuccessful())
