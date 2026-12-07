"""Decode every delivery video and check trace coverage, links and render sync."""
from pathlib import Path
import json,subprocess,concurrent.futures,hashlib
from html.parser import HTMLParser
import numpy as np
R=Path(__file__).resolve().parents[1];root=R/'artifacts/task40_manipulation'
def check_video(p):
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,nb_frames,duration','-of','json',str(p)]));stream=probe['streams'][0]
 decode=subprocess.run(['ffmpeg','-v','error','-i',str(p),'-f','null','-'],capture_output=True,text=True)
 assert decode.returncode==0 and not decode.stderr,(p,decode.stderr)
 assert int(stream['nb_frames'])>1 and float(stream['duration'])>0
 return {'path':str(p.relative_to(root)),**stream,'decode_ok':True,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
paths=sorted(root.glob('*/*_execution.mp4'));assert len(paths)==100,len(paths)
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:videos=list(pool.map(check_video,paths))
records=[]
for p in sorted(root.glob('*/result.json')):
 r=json.loads(p.read_text());folder=p.parent;t=np.load(folder/'trajectory.npz');m=json.loads((folder/'metrics.json').read_text());render=json.loads((folder/'render_validation.json').read_text())
 assert len(t['time'])==len(m)>1
 assert np.all(np.isfinite(t['qpos'])) and np.all(np.diff(t['time'])>0)
 assert r['execution_status'] in ['PASS','FAIL'] and r['sim_seconds']>0
 assert any(x['stage']['kind'] not in ['navigate','hold'] for x in m)
 assert r['success']==all(s['status']=='PASS' for s in r['stages'])
 assert render['pose_sync_max_error_m']<1e-5
 records.append({'task':r['task_id'],'scene':r['scene'],'frames':len(t['time']),'recorded_seconds':float(t['time'][-1]),'render_sync_error_m':render['pose_sync_max_error_m']})
assert len(records)==50 and len({x['task'] for x in records})==40
class Links(HTMLParser):
 def handle_starttag(self,tag,attrs):
  for k,v in attrs:
   if k in ['href','src','poster'] and not v.startswith(('http','#')):assert (root/v).exists(),v
(root/'video_validation.json').write_text(json.dumps({'validated':True,'video_count':len(videos),'trajectory_count':len(records),'videos':videos,'trajectories':records},ensure_ascii=False,indent=2))
Links().feed((root/'index.html').read_text());print('VALIDATED: 100 decoded videos; 50 physical manipulation traces; 40 task IDs; all report links.',flush=True)
