"""Compare all derived state/action rows with the two v3 SONIC export layouts."""
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from common import JOB_DIR,now,plan,read_json,write_json
from prepare_data import PSI_STATE,VECTORS,jsonl,source_selection
from real_data import read_episode,is_packed,matrix
def verify():
    name='real_robot';psi=JOB_DIR/'data/psi0'/name;native=JOB_DIR/'data/native'/name
    traces=jsonl(psi/'meta/episode_provenance.jsonl');n=0;frames=0;packed_frames=0
    for task,path,info,_,episodes in source_selection(name):
        for metadata in episodes:
            length=metadata['length'];m=traces[n];assert m['task_id']==task and m['source_episode_index']==metadata['episode_index'] and Path(m['source_root'])==path
            tab,raw=read_episode(Path(m['parquet']),info,length,PSI_STATE,VECTORS)
            f=f'data/chunk-000/episode_{n:06d}.parquet';a=pq.read_table(psi/f,columns=['states','action','timestamp']);b=pq.read_table(native/f,columns=list(VECTORS)+['timestamp'])
            assert (psi/'videos/chunk-000/observation.images.egocentric'/f'episode_{n:06d}.mp4').resolve()==Path(m['video'])
            assert (native/'videos/chunk-000/observation.images.ego_view'/f'episode_{n:06d}.mp4').resolve()==Path(m['video'])
            if is_packed(info):
                target_s=matrix(tab,'states',43,length);target_a=matrix(tab,'action',78,length);packed_frames+=length
            else:
                target_s=raw['observation.state'][:,PSI_STATE]
                target_a=np.concatenate([raw['action.motion_token'],raw['teleop.left_hand_joints'],raw['teleop.right_hand_joints']],axis=1)
            np.testing.assert_array_equal(matrix(a,'states',43,length),target_s)
            np.testing.assert_array_equal(matrix(a,'action',78,length),target_a)
            for key,width in VECTORS.items():np.testing.assert_array_equal(matrix(b,key,width,length),raw[key])
            np.testing.assert_array_equal(a['timestamp'].to_numpy(),tab['timestamp'].to_numpy());np.testing.assert_array_equal(b['timestamp'].to_numpy(),tab['timestamp'].to_numpy())
            frames+=length;n+=1
    assert (n,frames,packed_frames)==(160,158911,52752)
    write_json(JOB_DIR/'validation/row_equivalence.json',dict(status='passed',episodes=n,frames=frames,source=plan()['source_dataset'],packed_frames_unchanged=packed_frames,checked_at=now()))
    print('ROW_EQUIVALENCE_PASSED',n,frames,packed_frames)
if __name__=='__main__':verify()
