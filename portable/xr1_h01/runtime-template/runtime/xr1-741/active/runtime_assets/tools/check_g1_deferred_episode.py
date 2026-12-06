"""CPU-only saved-episode validation/publication with explicitly synthetic RGB.

Uses real Parquet, wire-state hashes, FFmpeg MP4 encoding/probing, and publication
rollback. No simulation, GPU, Isaac, SONIC, or live user-process operation.
"""
import base64
import copy
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import g1_deferred_episode as episode
import render_g1_deferred_dataset as driver
from g1_deferred_autorender import current_identity


def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=None if path.suffix=='.jsonl' else 2)+'\n')


def create_fixture(folder):
    raw=folder/'raw';stage=folder/'stage'
    asset=folder/'source.asset';asset.write_bytes(b'CPU FIXTURE; not a scene execution')
    cameras=['ego_view','left_wrist','right_wrist']
    manifest={'schema_version':1,'kind':'deferred_scene_render','scene':'FIXTURE','task':'FIXTURE',
        'camera_names':cameras,'camera_metadata':{name:{'resolution':[64,48],'requested_fps':20} for name in cameras},
        'source_files':[{'path':str(asset),'size':asset.stat().st_size,'sha256':episode._sha(asset)}],
        'producer':current_identity(),'model_dimensions':{'nq':1,'nv':1},'whiteboard_count':0}
    source=raw/'meta/scene_recording/source.json';dump(source,manifest);sha=episode._sha(source)
    dump(raw/'meta/scene_recording/source_link.json',{'manifest_path':str(folder/'producer/deferred_render_manifest.json'),
        'manifest_sha256':sha,'collector':current_identity()})
    features={f'observation.images.{name}':{'dtype':'video','shape':[48,64,3],
              'names':['height','width','channel']} for name in cameras}
    info={'total_episodes':1,'total_frames':2,'fps':50,'chunks_size':1000,'total_videos':0,
          'features':{'observation.state':{'dtype':'float64','shape':[1],'names':None}},
          'data_path':'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'}
    dump(raw/'meta/info.json',info);dump(raw/'meta/modality.json',{'state':{},'action':{},'video':{}})
    dump(raw/'meta/episodes.jsonl',{'episode_index':0,'length':2,'tasks':['CPU FIXTURE']})
    rows=[]
    for index in range(2):
        meta={'epoch':'FIXTURE','sequence':index,'sim_time':index*.02,'source_unix_s':1000.+index*.02,'status':'running'}
        encoded=json.dumps(meta).encode();state=struct.pack('!I',len(encoded))+encoded+np.array([index,0.],dtype='<f8').tobytes()
        snapshot={'schema_version':1,**{k:meta[k] for k in ('epoch','sequence','sim_time','source_unix_s')},
                  'state_b64':base64.b64encode(state).decode(),'state_sha256':hashlib.sha256(state).hexdigest(),
                  'layout_deleted':[],'manifest_path':str(folder/'producer/deferred_render_manifest.json'),
                  'manifest_sha256':sha}
        rows.append({'frame_index':index,'snapshot':snapshot,'duplicate_sequence':False})
    sidecar=raw/'scene_state/episode_000000.jsonl';sidecar.parent.mkdir(parents=True)
    sidecar.write_text(''.join(json.dumps(row)+'\n' for row in rows))
    data=raw/'data/chunk-000/episode_000000.parquet';data.parent.mkdir(parents=True)
    pq.write_table(pa.table({'frame_index':[0,1],'timestamp':[0.,.02],
        'observation.scene.sequence':[[0],[1]],'observation.scene.sim_time_s':[[0.],[.02]],
        'observation.scene.source_unix_s':[[1000.],[1000.02]]}),data)
    dump(raw/'meta/deferred_render.json',{'camera_mode':'deferred','status':'recording','sealed':False,
        'rgb_available':False,'manifest_sha256':sha,'expected_video_features':features,
        'expected_video_modality':{name:{'original_key':'observation.images.'+name} for name in cameras},
        'episodes':{'0':{'episode_index':0,'frame_count':2,'sidecar_rows':2,'parquet_rows':2,
                        'complete':True,'quality_complete':False,'sidecar_sha256':episode._sha(sidecar)}}})
    saved=episode.validate_saved_episode(raw,0)
    report={'schema_version':1,'status':'complete','physics_steps':0,'fps':50,
        'manifest_sha256':sha,'raw_info_sha256':saved['raw_info_sha256'],
        'episodes':[{k:saved[k] for k in ('episode_index','frame_count','sidecar_sha256',
                    'parquet_sha256','ordered_state_hashes_sha256')}]}
    videos={}
    for index,camera in enumerate(cameras):
        relative=saved['videos'][camera];path=stage/relative
        writer=driver._RawVideoWriter(path,50,64,48)
        for frame in range(2):writer.write(np.full((48,64,3),40+index*20+frame*5,dtype=np.uint8))
        writer.close()
        videos[camera]={'path':relative,'sha256':episode._sha(path),'frame_count':2,'width':64,'height':48,'fps':50}
    report['episodes'][0]['videos']=videos;dump(stage/'render_report.json',report)
    return raw,stage


class EpisodeChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.master=tempfile.TemporaryDirectory();cls.template=Path(cls.master.name)
        create_fixture(cls.template)

    @classmethod
    def tearDownClass(cls):cls.master.cleanup()

    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory();self.addCleanup(self.temporary.cleanup)
        folder=Path(self.temporary.name);self.raw=folder/'raw';self.stage=folder/'stage'
        shutil.copytree(self.template/'raw',self.raw);shutil.copytree(self.template/'stage',self.stage)

    def test_plan_allows_live_producer_collector_without_run_seal(self):
        with patch.object(driver,'reject_active_simulation',side_effect=AssertionError('session gate must not run')):
            plan=episode.build_episode_plan(self.raw,0,self.stage)
        self.assertTrue(plan['episode_mode']);self.assertNotIn('producer_seal',plan)
        self.assertEqual(plan['total_frames'],2)
        self.assertEqual(plan['manifest']['producer'],current_identity())

    def test_episode_not_saved_or_unsealed_rejected(self):
        with self.assertRaises(ValueError):episode.build_episode_plan(self.raw,1,self.stage)
        path=self.raw/'meta/deferred_render.json';value=episode._read(path);value['episodes']['0']['complete']=False;dump(path,value)
        with self.assertRaisesRegex(ValueError,'incomplete'):episode.build_episode_plan(self.raw,0,self.stage)

    def test_state_parquet_disagreement_rejected(self):
        data=self.raw/'data/chunk-000/episode_000000.parquet';table=pq.read_table(data).to_pydict()
        table['observation.scene.sequence'][1]=[999];pq.write_table(pa.table(table),data)
        with self.assertRaisesRegex(ValueError,'disagree'):episode.build_episode_plan(self.raw,0,self.stage)

    def test_publish_in_place_three_videos_no_reencode_and_no_raw_rewrite(self):
        saved=episode.validate_saved_episode(self.raw,0);result=episode.publish_episode_rgb(self.raw,self.stage,0)
        self.assertEqual(result['status'],'complete')
        for camera,video in result['videos'].items():
            target=self.raw/video['relative_path'];self.assertTrue(target.is_file())
            self.assertEqual(episode._sha(target),episode._sha(self.stage/video['relative_path']))
        self.assertEqual(episode._sha(saved['parquet_path']),saved['parquet_sha256'])
        self.assertEqual(episode._sha(saved['sidecar_path']),saved['sidecar_sha256'])
        info=episode._read(self.raw/'meta/info.json');meta=episode._read(self.raw/'meta/deferred_render.json')
        self.assertEqual(info['total_videos'],3);self.assertTrue(meta['rgb_available'])
        self.assertEqual(meta['status'],'recording');self.assertFalse(meta['sealed'])
        self.assertTrue(all('observation.images.'+name in info['features'] for name in result['videos']))
        self.assertFalse(self.raw.with_name(self.raw.name+'_rgb').exists())

    def test_refresh_recovers_metadata_after_native_raw_save(self):
        original={name:(self.raw/'meta'/name).read_bytes() for name in ('info.json','modality.json','deferred_render.json')}
        episode.publish_episode_rgb(self.raw,self.stage,0)
        for name,data in original.items():(self.raw/'meta'/name).write_bytes(data)
        result=episode.refresh_published_metadata(self.raw)
        self.assertEqual(result['status'],'complete')
        self.assertEqual(episode._read(self.raw/'meta/info.json')['total_videos'],3)

    def test_metadata_failure_rolls_back_all_new_videos_and_complete_marker(self):
        before={name:(self.raw/'meta'/name).read_bytes() for name in ('info.json','modality.json','deferred_render.json')}
        with patch.object(episode,'refresh_published_metadata',side_effect=RuntimeError('synthetic commit failure')):
            with self.assertRaisesRegex(RuntimeError,'commit failure'):episode.publish_episode_rgb(self.raw,self.stage,0)
        self.assertFalse(episode.publication_path(self.raw,0).exists())
        self.assertFalse(list((self.raw/'videos').rglob('*.mp4')))
        for name,data in before.items():self.assertEqual((self.raw/'meta'/name).read_bytes(),data)

    def test_bad_stage_video_hash_does_not_publish(self):
        report=episode._read(self.stage/'render_report.json');report['episodes'][0]['videos']['ego_view']['sha256']='0'*64
        dump(self.stage/'render_report.json',report)
        with self.assertRaisesRegex(ValueError,'SHA256'):episode.publish_episode_rgb(self.raw,self.stage,0)
        self.assertFalse(episode.publication_path(self.raw,0).exists())
        self.assertFalse(list((self.raw/'videos').rglob('*.mp4')))

    def test_refresh_detects_same_size_video_corruption(self):
        published=episode.publish_episode_rgb(self.raw,self.stage,0)
        path=self.raw/published['videos']['ego_view']['relative_path']
        data=bytearray(path.read_bytes());data[-1]^=1;path.write_bytes(data)
        with self.assertRaisesRegex(ValueError,'incomplete or missing'):episode.refresh_published_metadata(self.raw)

    def test_completed_publication_is_verified_and_idempotent(self):
        first=episode.publish_episode_rgb(self.raw,self.stage,0)
        self.assertEqual(episode.publish_episode_rgb(self.raw,self.stage,0),first)

    def test_discarded_episode_flag_preserved_in_publication(self):
        path=self.raw/'meta/info.json';info=episode._read(path);info['discarded_episode_indices']=[0];dump(path,info)
        path=self.raw/'meta/deferred_render.json';meta=episode._read(path);meta['episodes']['0']['discarded']=True;dump(path,meta)
        path=self.stage/'render_report.json';report=episode._read(path);report['raw_info_sha256']=episode._sha(self.raw/'meta/info.json');dump(path,report)
        saved=episode.validate_saved_episode(self.raw,0);self.assertTrue(saved['discarded'])
        published=episode.publish_episode_rgb(self.raw,self.stage,0);self.assertTrue(published['discarded'])
        self.assertEqual(episode._read(self.raw/'meta/info.json')['discarded_episode_indices'],[0])

    def test_closed_fully_rendered_session_has_complete_status(self):
        episode.publish_episode_rgb(self.raw,self.stage,0)
        path=self.raw/'meta/deferred_render.json';meta=episode._read(path)
        self.assertEqual(meta['status'],'recording');self.assertEqual(meta['rgb_status'],'complete')
        meta.update(sealed=True,status='pending');dump(path,meta)
        episode.refresh_published_metadata(self.raw)
        closed=episode._read(path);self.assertEqual(closed['status'],'complete')
        self.assertEqual(closed['rgb_status'],'complete')

    def test_existing_unowned_video_never_overwritten(self):
        saved=episode.validate_saved_episode(self.raw,0);path=self.raw/saved['videos']['ego_view']
        path.parent.mkdir(parents=True);path.write_bytes(b'unowned existing file')
        with self.assertRaises(FileExistsError):episode.publish_episode_rgb(self.raw,self.stage,0)
        self.assertEqual(path.read_bytes(),b'unowned existing file')

    def test_driver_cancel_marker_and_inplace_preflight(self):
        args=SimpleNamespace(dataset=self.raw,episode=0,in_place=True,output_dir=None,collector_handoff=None,
                             preflight_only=True,isaac_python=None)
        result=driver.run_episode_driver(args);self.assertEqual(result['status'],'preflight_pass')
        args.preflight_only=False
        def cancel(*args):raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):driver.run_episode_driver(args,runner=cancel)
        self.assertEqual(episode._read(episode.publication_path(self.raw,0))['status'],'cancelled')


if __name__=='__main__':unittest.main(verbosity=2)
