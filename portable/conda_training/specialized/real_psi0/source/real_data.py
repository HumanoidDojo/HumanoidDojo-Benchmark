"""Read the two exported SONIC layouts without changing their recorded commands."""
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq

RAW_CAMERA = 'observation.images.ego_view'
PSI_CAMERA = 'observation.images.egocentric'

def is_packed(info):
    return 'states' in info['features'] and 'action' in info['features']

def camera_key(info):
    keys = [k for k, v in info['features'].items() if v.get('dtype') == 'video']
    expected = PSI_CAMERA if is_packed(info) else RAW_CAMERA
    if keys != [expected] or info['features'][expected]['shape'] != [480, 640, 3]:
        raise ValueError('Unexpected SONIC camera layout')
    return expected

def joint_names(info):
    features = info['features']
    names = features['action.wbc']['names']
    if is_packed(info):
        if features['states']['shape'] != [43] or features['action']['shape'] != [78]:
            raise ValueError('Unexpected packed SONIC dimensions')
    elif features['observation.state']['names'] != names or features['action.motion_token']['shape'] != [64]:
        raise ValueError('Unknown raw SONIC joint or motion-token layout')
    camera_key(info)
    return names

def matrix(table, key, width, length):
    column = table[key].combine_chunks()
    if column.null_count or not np.all(np.asarray(column.value_lengths()) == width) or column.flatten().null_count:
        raise ValueError(f'Null or invalid {key} at length {length}')
    data = column.flatten().to_numpy(zero_copy_only=False).reshape(length, width).astype(np.float32, copy=False)
    if not np.isfinite(data).all():
        raise ValueError(f'Nonfinite {key}')
    return data

def read_episode(path, info, length, state_order, widths):
    common = ['action.wbc','observation.projected_gravity','teleop.left_hand_joints','teleop.right_hand_joints']
    packed = is_packed(info)
    layout = ['states','action'] if packed else ['observation.state','action.motion_token']
    table = pq.read_table(path, columns=common+layout+['timestamp','frame_index','episode_index','task_index'])
    if len(table) != length:
        raise ValueError(f'Episode length differs in {path}')
    arrays = {k: matrix(table,k,widths[k],length) for k in common}
    if packed:
        state = matrix(table,'states',43,length)
        action = matrix(table,'action',78,length)
        arrays['observation.state'] = state[:, np.argsort(state_order)]
        arrays['action.motion_token'] = action[:, :64]
        np.testing.assert_array_equal(arrays['observation.state'][:,state_order], state)
        np.testing.assert_array_equal(np.concatenate([arrays['teleop.left_hand_joints'], arrays['teleop.right_hand_joints']], axis=1), action[:,64:])
    else:
        arrays.update({k:matrix(table,k,widths[k],length) for k in layout})
    timestamps = table['timestamp'].to_numpy().reshape(-1)
    np.testing.assert_allclose(timestamps, np.arange(length)/info['fps'], rtol=0, atol=1e-5)
    return table, arrays
