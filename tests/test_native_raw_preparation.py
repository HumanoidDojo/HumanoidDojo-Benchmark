"""Raw preparation evidence must reject changed input or converted numeric data."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('original_native_raw',ROOT/'portable/conda_training/specialized/native_v4/prepare_data.py')
raw=importlib.util.module_from_spec(spec);spec.loader.exec_module(raw)


class OriginalRawPreparation(unittest.TestCase):
    def test_original_raw_checksum_identity_is_required(self):
        expected={'task/data.parquet':{'bytes':3,'sha256':'original'}}
        self.assertEqual(raw.verify_reference(expected,expected)['checked_files'],1)
        with self.assertRaises(ValueError):raw.verify_reference({'task/data.parquet':{'bytes':3,'sha256':'changed'}},expected)
        with self.assertRaises(ValueError):raw.verify_reference({},expected)

    @unittest.skipUnless(importlib.util.find_spec('numpy') and importlib.util.find_spec('pyarrow'),'Requires CPU numpy and pyarrow')
    def test_prepared_comparison_allows_private_paths_but_rejects_changed_arrays(self):
        import numpy as np
        import pyarrow as pa
        import pyarrow.parquet as pq
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);a=base/'a';b=base/'b'
            for directory in (a,b):
                (directory/'meta').mkdir(parents=True);(directory/'arrays/000000').mkdir(parents=True);(directory/'data/chunk-000').mkdir(parents=True)
                for name in ('info.json','stats.json','modality.json','tasks.jsonl','episodes.jsonl','episodes_stats.jsonl'):
                    (directory/'meta'/name).write_text('{}\n')
                np.save(directory/'arrays/000000/state.npy',np.ones((1,2),dtype=np.float32))
                row=dict(episode_index=0,length=1,tasks=['same instruction'],task_index=7,source_episode=49,start=0,end=1,
                         source_video=str(base/'same-source.mp4'),array_directory=str(directory/'arrays/000000'))
                (directory/'episodes.json').write_text(json.dumps([row]))
                pq.write_table(pa.table({'state':[[1.,2.]]}),directory/'data/chunk-000/episode_000000.parquet')
            self.assertTrue(raw.compare_views(a,b)['passed'])
            np.save(b/'arrays/000000/state.npy',np.zeros((1,2),dtype=np.float32))
            with self.assertRaisesRegex(ValueError,'Converted view differs'):
                raw.compare_views(a,b)


if __name__=='__main__':unittest.main()
