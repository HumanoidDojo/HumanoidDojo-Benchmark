"""Actual typed numeric and full-video checks for the read-only Real audit."""
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('real_data_check',ROOT/'portable/real/check_data.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class RealDataTests(unittest.TestCase):
    def table(self, *, invalid=None):
        import numpy as np
        import pyarrow as pa
        state=np.zeros((2,46),np.float32);state[:,-1]=-1
        action=np.zeros((2,78),np.float32)
        if invalid=='nan':state[1,7]=np.nan
        frame=[1,0] if invalid=='order' else [0,1]
        return pa.table({'observation.state':pa.array(state.tolist(),type=pa.list_(pa.float32())),
                         'action':pa.array(action.tolist(),type=pa.list_(pa.float32())),
                         'timestamp':pa.array([0,1/30],type=pa.float32()),
                         'frame_index':pa.array(frame,type=pa.int64()),
                         'episode_index':pa.array([0,0],type=pa.int64()),
                         'index':pa.array([0,1],type=pa.int64()),
                         'task_index':pa.array([0,0],type=pa.int64())})

    def check(self, table):
        return audit.check_episode(table,dict(length=2,episode_index=0,tasks=['test']),
                                   dict(fps=30),0,{0:'test'})

    def test_native_numeric_frames_and_corruption(self):
        self.assertEqual(self.check(self.table())['frames'],2)
        with self.assertRaisesRegex(ValueError,'nonfinite'):
            self.check(self.table(invalid='nan'))
        with self.assertRaisesRegex(ValueError,'frame_index'):
            self.check(self.table(invalid='order'))

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'CPU ffmpeg/ffprobe required')
    def test_full_video_decode_and_frame_mismatch(self):
        with tempfile.TemporaryDirectory() as temporary:
            path=Path(temporary)/'two-frames.mp4'
            subprocess.run([shutil.which('ffmpeg'),'-nostdin','-v','error','-f','lavfi','-i',
                            'color=c=blue:s=640x480:r=30','-frames:v','2','-threads','1',
                            '-c:v','libx264','-pix_fmt','yuv420p',str(path)],check=True)
            job=dict(task='test',episode=0,path=path,frames=2,sha256=audit.sha(path))
            result=audit.check_video(job,shutil.which('ffmpeg'),shutil.which('ffprobe'))
            self.assertEqual(result['frames_decoded'],2)
            with self.assertRaisesRegex(ValueError,'frame count'):
                audit.check_video(dict(job,frames=3),shutil.which('ffmpeg'),shutil.which('ffprobe'))

    def test_output_cannot_write_into_original_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);output=root/'output'
            result=subprocess.run([sys.executable,'-I','-B',str(ROOT/'portable/real/check_data.py'),
                                   '--dataset-root',str(root),'--output',str(output)],
                                  capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertFalse(output.exists())
            self.assertIn('separate from the original dataset',result.stderr)

    def test_original_converter_can_be_relocated_but_not_changed_or_self_compared(self):
        import json
        source=ROOT/'portable/conda_training/specialized/native_v4'
        provenance=json.loads((source/'provenance.json').read_text())
        with tempfile.TemporaryDirectory() as temporary:
            before,after=[Path(temporary)/name for name in ['before','after']]
            for folder in [before,after]:
                folder.mkdir()
                for name in ['prepare_data.py','common.py']:
                    shutil.copyfile(source/'source/real_job'/name,folder/name)
            audit.converter_sources(before/'prepare_data.py',after/'prepare_data.py',provenance)
            with self.assertRaisesRegex(ValueError,'separate'):
                audit.converter_sources(before/'prepare_data.py',before/'prepare_data.py',provenance)
            with (after/'prepare_data.py').open('a') as stream:stream.write('\n# changed copy\n')
            with self.assertRaisesRegex(ValueError,'hash pin'):
                audit.converter_sources(before/'prepare_data.py',after/'prepare_data.py',provenance)


if __name__=='__main__':
    unittest.main()
