"""Added point66 data view over the unchanged Main XR1 state46/action78 reader."""
from collections import OrderedDict
import importlib.util
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from contracts import tactile_contract,validate_touch

FROZEN=Path(os.environ['GRIPPER_POINT_XR1_BASE'])
spec=importlib.util.spec_from_file_location('_unchanged_gripper_xr1_base',FROZEN/'h01_data.py')
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
STATE_DIM=46;ACTION_DIM=78;IMAGE_KEY=base.IMAGE_KEY


class H01Dataset(base.H01Dataset):
    def __init__(self,root,horizon=30,tactile=True,contract=None):
        if not tactile or contract is None:raise ValueError('Added point recipe requires actual recorded tactile input')
        self.contract=tactile_contract(contract,50);self._touch=OrderedDict();self.fps=50
        super().__init__(root,horizon=horizon)

    def _load_source(self,root):
        start=len(self.episodes);super()._load_source(root)
        for ep in self.episodes[start:]:
            info=__import__('json').loads((root/'meta/info.json').read_text());index=ep['episode_index']
            path=root/info['data_path'].format(episode_index=index,episode_chunk=index//info['chunks_size'])
            table=pq.read_table(path,columns=['observation.tactile.tacmap'])
            if table['observation.tactile.tacmap'].type.value_type!=pa.float32():raise ValueError('Tactile storage dtype must remain float32')
            touch=np.asarray(table['observation.tactile.tacmap'].to_pylist(),dtype=np.float32)
            if touch.shape!=(len(ep['state']),66):raise ValueError('Recorded tactile rows do not align with state/action')
            packed=touch.reshape(-1,2,1,3,11);valid=np.asarray(self.contract['valid_mask'],dtype=bool)
            if not np.isfinite(packed).all() or (packed<0).any() or (packed>1).any() or (packed[:,:,0][:,~valid]!=0).any():
                raise ValueError('Recorded native point depths violate their contract')
            ep['tactile_parquet']=str(path)

    def __getitem__(self,index):
        result=super().__getitem__(index);ep,frame,*_=self.normalized_vectors(index)
        if ep not in self._touch:
            if len(self._touch)>=2:self._touch.popitem(last=False)
            table=pq.read_table(self.episodes[ep]['tactile_parquet'],columns=['observation.tactile.tacmap'])
            self._touch[ep]=np.asarray(table['observation.tactile.tacmap'].to_pylist(),dtype=np.float32)
        result['tactile']=torch.from_numpy(validate_touch(self._touch[ep][frame],self.contract))
        result['tactile_present']=torch.ones(2,dtype=torch.bool)
        return result

    def metadata(self):
        value=super().metadata();value.update(tactile_shape=[2,1,3,11],recorded_tactile_values=66,
            tactile_preprocessing='identity; original normalized depth; no interpolation or second normalization',
            tactile_encoder='added_point66_taxel_id_mlp_four_queries_per_hand',
            support_status='added_gripper_point_no_original_complete_baseline')
        return value
