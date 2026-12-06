"""Run exactly the frozen H01/01 case, retaining 50Hz MuJoCo integration states."""
import argparse,hashlib,json,socket,struct,sys,types,time
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--run',type=Path,required=True);args=p.parse_args()
root=args.root;run=args.run;dep=root/'runtime/xr1-741/deployment';active=root/'runtime/xr1-741/active'
sys.path.insert(0,str(active/'releases/outcome_compact_v2_20261202'))
from native_worker import paths
paths(json.loads((dep/'config.json').read_text()))
import mujoco as mj,numpy as np
from PIL import Image
from trajectory_archive import HOT_MODEL_FIELDS
class Policy:
    def __init__(self,address,prompt,spec,timeout):
        self.sock=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.sock.settimeout(timeout);self.sock.connect('/exchange/policy.sock');self.stream=self.sock.makefile('rb')
        value=prompt.encode();self.sock.sendall(struct.pack('<H',len(value))+value)
    def __call__(self,rgb,state,seed):
        self.sock.sendall(struct.pack('<Q',seed)+np.asarray(state,dtype='<f4').tobytes()+rgb.tobytes())
        value=self.stream.read(30*78*4)
        if len(value)!=30*78*4:raise RuntimeError('Truncated policy reply')
        return np.frombuffer(value,dtype='<f4').reshape(30,78).copy()
    def close(self):self.stream.close();self.sock.close()
sys.modules['transport']=types.SimpleNamespace(SocketPolicy=Policy)
class Recorder:
    def __init__(self,env,path,**kwargs):
        self.env=env;self.path=Path(path);self.path.mkdir();self.states=[];self.times=[];self.inferences=[];self.controls=[];self.spec=mj.mjtState.mjSTATE_INTEGRATION;self.last_global=0
        self.manifest={'identity':kwargs['identity'],'case':kwargs['case'],'task_spec':kwargs['task_spec'],'schema':'local-50hz-mujoco-integration-v1','policy_input_renderer':'741 Figure Dojo PathTracing','sample_rate_hz':50}
        mj.mj_saveModel(env.model,str(self.path/'scene.mjb'));self.model_digest=self.digest()
    def digest(self):
        h=hashlib.sha256()
        for n in HOT_MODEL_FIELDS:
            if hasattr(self.env.model,n):h.update(n.encode());h.update(getattr(self.env.model,n).tobytes())
        return h.hexdigest()
    def capture(self,kind,phase,global_step,scored_step):
        self.last_global=global_step
        if kind=='physics' and global_step%10:return
        if kind=='inference_state':return
        t=float(self.env.data.time)
        if self.times and abs(t-self.times[-1])<1e-9:return
        v=np.empty(mj.mj_stateSize(self.env.model,self.spec));mj.mj_getState(self.env.model,self.env.data,v,self.spec)
        assert np.isfinite(v).all();self.states.append(v);self.times.append(t)
    def control(self,index,command,**kwargs):
        self.controls.append((index,kwargs['global_step'],kwargs['scored_step'],np.asarray(kwargs['token']).copy(),np.asarray(kwargs['hands']).copy()))
    def inference(self,index,**kwargs):
        self.inferences.append({k:kwargs[k] for k in ['state','actions','seed','global_step','scored_step','latency_s']})
        if index==0:
            Image.fromarray(kwargs['rgb']).save(self.path.parent/'first-isaac-observation.png')
            np.savez_compressed(self.path/'first-policy-input-output.npz',rgb=kwargs['rgb'],state=kwargs['state'],actions=kwargs['actions'],seed=kwargs['seed'])
        Image.fromarray(kwargs['rgb']).save(self.path.parent/'latest-isaac-observation.png')
        if index%50==0:print(json.dumps({'policy_calls':index+1,'scored_s':kwargs['scored_step']*.002}),flush=True)
    def close(self,finish_reason,error):
        self.capture('terminal','scored',self.last_global,max(0,self.last_global-1000))
        unchanged=self.digest()==self.model_digest
        np.savez_compressed(self.path/'states.npz',states=np.stack(self.states),timestamps=np.asarray(self.times),state_spec=int(self.spec))
        if self.inferences:
            np.savez_compressed(self.path/'policy-requests.npz',**{k:np.asarray([r[k] for r in self.inferences]) for k in self.inferences[0]})
        report={'source':'Fresh local XR-1 inference aligned to 741 H01/01, not archived action replay','sample_rate_hz':50,'mujoco_version':mj.__version__,'state_count':len(self.times),'start_time':self.times[0],'end_time':self.times[-1],'includes_stance_seconds':2,'model_static_fields_unchanged':unchanged,'policy_calls':len(self.inferences),'finish_reason':finish_reason,'error':error}
        (self.path/'recording.json').write_text(json.dumps(report,indent=2));self.manifest.update(complete=error is None and unchanged,finish_reason=finish_reason,error=error,frames=len(self.times),end_time=self.times[-1]);(self.path/'manifest.json').write_text(json.dumps(self.manifest,ensure_ascii=False,indent=2))
        assert unchanged,'Mutable model changes require an extended recorder'
sys.modules['compact_recorder']=types.SimpleNamespace(CompactRecorder=Recorder)
from collect_trial import collect
collect(types.SimpleNamespace(config=dep/'config.json',checkpoint=dep/'checkpoint.json',task='H01',trial=1,output=run/'simulation',policy_socket='/exchange/policy.sock',progress=run/'progress.json',max_control_steps=9000,smoke=False,barrier=None))
