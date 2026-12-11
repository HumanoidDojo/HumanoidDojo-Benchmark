"""Create current-frame tactile sidecar and native Xiaomi JSON/config, only in this job."""
from pathlib import Path
import sys,json,numpy as np,pyarrow.parquet as pq,yaml,hashlib,subprocess
J=Path(__file__).resolve().parent;B=Path('/gaozt-test1/guoerxin/guobench')
OLD=B/'jobs/xiaomi_xr1_oden50_40k_20261130';SRC=J.parent/'data/H05/30hz'
sys.path[:0]=[str(OLD/'code/xr1/scripts/data'),str(OLD/'code/xr1')]
from locomanilab_sonic_to_xr1_json import PROMPT_TEMPLATE
def convert_table(table,modality,info,video,task,episode_id):
 state=np.asarray(table["observation.state"].to_pylist(),np.float32);action=np.asarray(table["action"].to_pylist(),np.float32)
 assert state.shape==(len(table),46) and action.shape==(len(table),78)
 assert np.allclose(np.linalg.norm(state[:,43:46],axis=1),1,atol=.03)
 return dict(embodiment="g1_sonic_dex3",fps=info["fps"],trajectory_type="success",time="episode_000000",num_frames=len(table),source_episode_index=0,instruction={"general":[{"images":["observations.ego"],"conversations":[{"from":"human","value":PROMPT_TEMPLATE.format(task=task)},{"from":"gpt","value":""}]}]},observations={"ego":[{"path":str(video),"start":0,"crop_bbox":None}]},proprios={"joint_pos":state.tolist()},actions={"motion_token":action[:,:64].tolist(),"left_hand_joints":action[:,64:71].tolist(),"right_hand_joints":action[:,71:78].tolist()})
from gripper_stats import accumulate
info=json.loads((SRC/'meta/info.json').read_text());mod=json.loads((SRC/'meta/modality.json').read_text())
tasks={r['task_index']:r['task'] for r in map(json.loads,(SRC/'meta/tasks.jsonl').read_text().splitlines())}
p=SRC/'data/chunk-000/episode_000000.parquet';t=pq.read_table(p);v=SRC/'videos/chunk-000/observation.images.ego_view/episode_000000.mp4'
assert len(t)==info['total_frames'] and info['total_episodes']==1
out=J/'json';out.mkdir(exist_ok=True)
episode=convert_table(t,mod,info,v,tasks[int(t['task_index'][0].as_py())],0)
(out/'episode_000000.json').write_text(json.dumps(episode))
tac=np.array(t['observation.tactile.tacmap'].to_pylist(),dtype=np.float32).reshape(len(t),2,1,3,11)
assert np.isfinite(tac).all() and tac.min()>=0 and tac.max()<=1
np.save(J/'tactile_current_frame.npy',tac)
contact_frames=np.argsort(tac.reshape(len(tac),-1).sum(1))[-4:].tolist()
assert all(np.any(tac[i]>0) for i in contact_frames)
mean,std,q01,q99,count,n=accumulate(out,30,'wuji20')
c=yaml.safe_load((OLD/'smoke.yaml').read_text())
c['data']['type']='TactileSonicDataModule';c['data']['params']['max_steps']=8
c['data']['params']['train_datasets']=dict(layout='wuji20',batch_size=1,action_length=30,paths=[str(out)],mean=mean.tolist(),std=std.tolist(),q01=q01.tolist(),q99=q99.tolist(),tactile_array=str(J/'tactile_current_frame.npy'),contact_frames=contact_frames)
c['model']['type']='TactileRunner';c['model']['params']['model']['type']='TactileXR1'
c['model']['params']['model'].update(action_dim=78,state_dim=46)
c['trainer'].update(devices=2,max_steps=8,save_interval=10000,default_root_dir=str(J/'output'),project='tactile_smoke',exp_name='xiaomi',log_every_n_steps=1)
c['trainer']['strategy']['params'].update(allgather_bucket_size=50000000,reduce_bucket_size=50000000)
c['trainer']['scheduler']['params'].update(num_training_steps=8,num_warmup_steps=0,warmup_lr_start=2e-5,max_lr=2e-5,min_lr=2e-5)
(J/'config.yaml').write_text(yaml.safe_dump(c,sort_keys=False))
report=dict(status='PASS',frames=count,fps=30,state_dim=46,action_dim=78,tactile_shape=list(tac.shape),selected_frames=contact_frames,
    selected_sums_by_hand={str(i):tac[i].reshape(2,-1).sum(1).tolist() for i in contact_frames},raw_max=float(tac.max()),
    current_frame_exact=True,source_parquet=str(p),source_parquet_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),normalization='already 0..1; no rescale',
    video=str(v),video_sha256=hashlib.sha256(v.read_bytes()).hexdigest(),native_converter=str(OLD/'code/xr1/scripts/data/wuji_sonic_to_xr1_json.py'))
(J/'data_validation.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
