"""Semantic and failure checks; tiny generated data is never presented as real training evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from fractions import Fraction

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from convert import convert, permutations, inside, read, write, lines, sha, HERE, CAM
from train_entry import tensor_header, inspect_view


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir='/tmp')
        self.base = Path(self.temp.name)
        self.source = self.base/'input'
        (self.source/'meta').mkdir(parents=True)
        self.contract = read(HERE/'contract.json')
        self.names = self.contract['state_names'] + self.contract['ignored_state_names']
        self.info = dict(codebase_version='v2.1',fps=30,total_episodes=1,total_frames=4,total_tasks=1,
                         chunks_size=1000,splits={'train':'0:1'},
                         data_path='data/episode_{episode_index:06d}.parquet',
                         video_path='videos/{video_key}/episode_{episode_index:06d}.mp4',
                         features={k:dict(dtype='int64',shape=[1],names=None) for k in ['timestamp','frame_index','episode_index','index','task_index']})
        self.info['features'].update({'observation.state':dict(shape=[46],names=self.names),
                                     'action':dict(shape=[78],names=self.contract['action_names']),
                                     CAM:dict(dtype='video',shape=[16,16,3],info={'video.fps':30})})
        write(self.source/'meta/info.json',self.info)
        prompt='Pick up the cardboard box from the table.'
        lines(self.source/'meta/episodes.jsonl',[dict(episode_index=0,length=4,tasks=[prompt])])
        lines(self.source/'meta/tasks.jsonl',[dict(task_index=0,task=prompt)])
        self.raw_state = np.arange(4*46,dtype=np.float32).reshape(4,46)
        self.raw_action = np.arange(4*78,dtype=np.float32).reshape(4,78)
        table=pa.table({'observation.state':self.raw_state.tolist(),'action':self.raw_action.tolist(),
                        'timestamp':np.arange(4)/30,'frame_index':np.arange(4),'episode_index':[0]*4,
                        'task_index':[0]*4,'index':np.arange(4)})
        (self.source/'data').mkdir()
        pq.write_table(table,self.source/'data/episode_000000.parquet')
        video=self.source/f'videos/{CAM}/episode_000000.mp4'
        video.parent.mkdir(parents=True)
        with av.open(str(video),'w') as container:
            stream=container.add_stream('mpeg4',rate=30)
            stream.width=16;stream.height=16;stream.pix_fmt='yuv420p'
            for i in range(4):
                frame=av.VideoFrame.from_ndarray(np.full((16,16,3),i*30,dtype=np.uint8),format='rgb24')
                frame.pts=i;frame.time_base=Fraction(1,30)
                for packet in stream.encode(frame):container.mux(packet)
            for packet in stream.encode():container.mux(packet)

    def tearDown(self):
        self.temp.cleanup()

    def run_convert(self, **kwargs):
        return convert(self.source,self.base/'view',kwargs.get('task','H01'),
                       kwargs.get('numbering',self.contract['numbering_version']),kwargs.get('episodes'))

    def test_semantics_roundtrip_no_source_mutation(self):
        before={str(p):sha(p) for p in self.source.rglob('*') if p.is_file()}
        result=self.run_convert()
        table=pq.read_table(self.base/'view/data/chunk-000/episode_000000.parquet')
        np.testing.assert_array_equal(table['states'].to_pylist(),self.raw_state[:,:43])
        np.testing.assert_array_equal(table['action'].to_pylist(),self.raw_action)
        self.assertEqual(before,{str(p):sha(p) for p in self.source.rglob('*') if p.is_file()})
        self.assertFalse(any(p.is_symlink() for p in (self.base/'view').rglob('*')))
        self.assertEqual(result['frames'],4)
        self.assertEqual(inspect_view(self.base/'view')['episodes'],1)

    def test_names_override_physical_column_order(self):
        perm=np.arange(46)[::-1]
        info=copy.deepcopy(self.info)
        info['features']['observation.state']['names']=[self.names[i] for i in perm]
        state_perm=permutations(info,self.contract)['observation.state']
        np.testing.assert_array_equal(self.raw_state[:,perm][:,state_perm],self.raw_state[:,:43])

    def test_duplicate_or_unknown_joint_names_rejected(self):
        for name in [self.names[1],'unexpected_joint']:
            info=copy.deepcopy(self.info);info['features']['observation.state']['names'][0]=name
            with self.assertRaises(ValueError):permutations(info,self.contract)

    def test_bad_namespace_and_missing_episode_rejected(self):
        for kw in [dict(numbering='unknown'),dict(task='H99'),dict(task='H02'),dict(episodes=[3]),dict(episodes=[0,0])]:
            with self.assertRaises(ValueError):self.run_convert(**kw)
        self.assertFalse((self.base/'view').exists())

    def test_non_30hz_and_heldout_rejected(self):
        self.info['fps']=50;write(self.source/'meta/info.json',self.info)
        with self.assertRaises(ValueError):self.run_convert()
        self.info['fps']=30;self.info['splits']={'train':'1:1'};write(self.source/'meta/info.json',self.info)
        with self.assertRaises(ValueError):self.run_convert()

    def test_path_escape_and_external_symlink_rejected(self):
        with self.assertRaises(ValueError):inside(self.source,'../outside')
        external=self.base/'outside';external.write_text('test')
        (self.source/'escape').symlink_to(external)
        with self.assertRaises(ValueError):inside(self.source,'escape')

    def test_missing_video_leaves_no_partial_view(self):
        (self.source/f'videos/{CAM}/episode_000000.mp4').unlink()
        with self.assertRaises(ValueError):self.run_convert()
        self.assertFalse((self.base/'view').exists())
        self.assertFalse(list(self.base.glob('.psi0-building-*')))

    def test_existing_or_source_output_rejected(self):
        with self.assertRaises(ValueError):convert(self.source,self.source/'new','H01',self.contract['numbering_version'])
        nested=self.base/'Dataset.v4/Apartment/H01/30hz'
        nested.mkdir(parents=True)
        with self.assertRaises(ValueError):convert(nested,self.base/'Dataset.v4/derived','H01',self.contract['numbering_version'])
        self.assertFalse((self.base/'Dataset.v4/derived').exists())
        self.run_convert()
        with self.assertRaises(ValueError):self.run_convert()

    def test_modified_view_or_truncated_weights_rejected(self):
        self.run_convert()
        (self.base/'view/meta/stats_psi0.json').write_text('{}')
        with self.assertRaises(ValueError):inspect_view(self.base/'view')
        p=self.base/'bad.safetensors';p.write_bytes(b'broken')
        with self.assertRaises(ValueError):tensor_header(p)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    write('/output/tests.json',dict(status='passed' if result.wasSuccessful() else 'failed',
                                  tests=result.testsRun, failures=len(result.failures),errors=len(result.errors),
                                  scope='synthetic semantic and failure contracts; real episode tested separately'))
    if not result.wasSuccessful():raise SystemExit(1)
