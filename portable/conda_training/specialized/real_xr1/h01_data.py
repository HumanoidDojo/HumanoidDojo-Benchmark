"""Added Real XR1 reader: original XR1 statistics/chunking/image path, Real43 state.

This43-dimensional recipe is optional added support. The original native-v4
Real46 XR1 baseline is separate and must remain the preserved default.
The frozen H01 reader remains unchanged and supplies statistics, chunk padding,
video decoding and model-facing sample formatting through inheritance.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

REPO=Path(__file__).resolve().parents[4]
FROZEN=Path(os.environ.get('REAL_XR1_FROZEN',str(REPO/'benchmark/sources/models/XR-1')))
spec=importlib.util.spec_from_file_location('_real_xr1_unchanged_base_reader',FROZEN/'h01_data.py')
base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)

STATE_DIM=43
ACTION_DIM=78
IMAGE_KEY=base.IMAGE_KEY
LEG=('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')
ARM=('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')
BODY_NAMES=tuple(f'{side}_{joint}_joint' for side in ('left','right') for joint in LEG)+('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')+tuple(f'{side}_{joint}_joint' for side in ('left','right') for joint in ARM)
HAND_SOURCE=('index_0','index_1','middle_0','middle_1','thumb_0','thumb_1','thumb_2')
HAND_REAL=('thumb_0','thumb_1','thumb_2','index_0','index_1','middle_0','middle_1')
INPUT_NAMES=BODY_NAMES+tuple(f'{side}_hand_{joint}_joint' for side in ('left','right') for joint in HAND_SOURCE)+('gravity_x','gravity_y','gravity_z')
OUTPUT_NAMES=BODY_NAMES+tuple(f'{side}_hand_{joint}_joint' for side in ('left','right') for joint in HAND_REAL)


def state_indices(info):
    feature=info['features']['observation.state'];names=feature['names']
    if feature['shape']!=[46] or len(names)!=46 or set(names)!=set(INPUT_NAMES):
        raise ValueError('Added Real XR1 requires the documented native state46 body29/hands14/gravity3 joint names')
    return [names.index(name) for name in OUTPUT_NAMES]


class H01Dataset(base.H01Dataset):
    def __init__(self,root,horizon=30):
        self.state_mappings=[]
        super().__init__(root,horizon=horizon)

    def _load_source(self,root):
        info=json.loads((root/'meta/info.json').read_text())
        if info['fps']!=30 or info['codebase_version']!='v2.1' or info['total_episodes']!=50:
            raise ValueError('Added Real XR1 recipe selects existing official30Hz/50episode task data')
        if info['features']['action']['shape']!=[78]:raise ValueError('Recorded action78 is required without truncation or padding')
        order=state_indices(info)
        tasks={r['task_index']:r['task'] for r in self._lines(root,'tasks')}
        cameras=[key for key,value in info['features'].items() if value.get('dtype')=='video']
        if cameras!=['observation.images.ego_view'] or info['features'][cameras[0]]['shape']!=[480,640,3]:
            raise ValueError('The original egocentric RGB640x480 recording is required')
        count=0;offset=self.ends[-1] if self.ends else 0;start=len(self.episodes)
        for row in self._lines(root,'episodes'):
            index=row['episode_index'];fields=dict(episode_index=index,episode_chunk=index//info['chunks_size'],video_key=cameras[0])
            parquet=root/info['data_path'].format(**fields);video=root/info['video_path'].format(**fields)
            table=pq.read_table(parquet,columns=['observation.state','action','frame_index','task_index','timestamp'])
            if table['observation.state'].type.value_type!=pa.float32() or table['action'].type.value_type!=pa.float32():
                raise ValueError('Original float32 state/action storage is required')
            raw=base.column_array(table['observation.state']);action=base.column_array(table['action'])
            if raw.shape!=(row['length'],46) or action.shape!=(row['length'],78) or not np.isfinite(raw).all() or not np.isfinite(action).all():
                raise ValueError('Real state/action fields are incomplete or nonfinite')
            np.testing.assert_array_equal(base.column_array(table['frame_index']),np.arange(len(raw)))
            np.testing.assert_allclose(base.column_array(table['timestamp']),np.arange(len(raw))/30,rtol=0,atol=1e-5)
            if not video.is_file() or video.stat().st_size==0:raise FileNotFoundError(video)
            state=np.ascontiguousarray(raw[:,order],dtype=np.float32)
            action=np.ascontiguousarray(action,dtype=np.float32)
            labels=base.column_array(table['task_index']).tolist()
            self.episodes.append(dict(state=torch.from_numpy(state),action=torch.from_numpy(action),
                tasks=[tasks[value] for value in labels],video=str(video),episode_index=index))
            count+=len(raw);self.ends.append(offset+count)
        if count!=info['total_frames'] or len(self.episodes)-start!=info['total_episodes']:
            raise ValueError('Original Real episode/frame counts differ')
        self.joint_names=list(OUTPUT_NAMES)
        self.sources.append(dict(dataset_path=str(root),episodes=len(self.episodes)-start,frames=count))
        self.state_mappings.append(dict(dataset_path=str(root),source_indices=order,
            source_info_sha256=hashlib.sha256((root/'meta/info.json').read_bytes()).hexdigest()))

    def metadata(self):
        return dict(datasets=self.sources,sampling='uniform_over_frames',fps=30,episodes=len(self.episodes),frames=len(self),
            state_dim=43,action_dim=78,state_joint_names=list(OUTPUT_NAMES),action_horizon=self.horizon,
            state_order=['body29','left_virtual_hand7_thumb_first','right_virtual_hand7_thumb_first'],
            state_mappings=self.state_mappings,omitted_source_fields=['gravity_x','gravity_y','gravity_z'],
            action_order=['recorded_motion_token64','recorded_teleop_left7','recorded_teleop_right7'],
            action_dimensions=[64,7,7],camera_mapping={'observation.images.ego_view':IMAGE_KEY},
            normalization={key:{name:value.tolist() for name,value in stats.items()} for key,stats in self.stats.items()},
            support_status='added_real_xr1_recipe_no_original_complete_baseline',resampling=False,new_split=False)
