"""Clients share one Isaac process; physics and observations remain independent."""
import hashlib,json,os,socket,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from isaac_bridge import IsaacObservation
from isaac_transport import send,receive

class SharedObservation(IsaacObservation):
    def __init__(self,env,config,output):
        import mujoco
        self.env,self.config=env,config;self.output=Path(output)/'isaac';self.output.mkdir(parents=True,exist_ok=False)
        self.sequence=0;self.closed=False;self.started=time.monotonic();self.child=self.log=None
        self.report=dict(renderer='Isaac Sim RTX',mode='synchronous_shared_observation',physics='MuJoCo',physx_steps=0,
            frames=0,status='prepared',geometry='exact compiled MuJoCo model via USDExporter')
        model_path=self.output/'model.mjb';mujoco.mj_saveModel(env.model,str(model_path))
        h=hashlib.sha256()
        with model_path.open('rb') as f:
            for b in iter(lambda:f.read(8<<20),b''):h.update(b)
        settings=dict(config,camera_id=int(env.camera_id),resolution=[640,480])
        (self.output/'settings.json').write_text(json.dumps(settings,indent=2))
        self.socket=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);self.socket.settimeout(config['startup_timeout_s'])
        self.socket.connect(os.environ['GUOBENCH_RENDER_SOCKET'])
        send(self.socket,op='register',observation_output=str(Path(output).absolute()),worker_pid=os.getpid(),model_path=str(model_path),model_sha=h.hexdigest(),settings=json.dumps(settings))
        response=receive(self.socket)
        if str(response.get('status'))!='READY':raise RuntimeError(str(response))
        self.report.update(status='ready',renderer_pid=int(response['pid']),shared_instance=True)
        self.socket.settimeout(config['request_timeout_s'])

    def close(self):
        if self.closed:return
        self.closed=True
        if self.socket:self.socket.close()
        self.report.update(status='closed',wall_seconds=time.monotonic()-self.started)
        (self.output/'bridge_report.json').write_text(json.dumps(self.report,indent=2))
