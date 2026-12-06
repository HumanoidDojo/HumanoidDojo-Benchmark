"""Versioned observer replay. Raw physics evidence remains in its runtime namespace."""
import json,pathlib,sys,os
from task_registry import TaskRegistry,replay_runtime
B=pathlib.Path('/bundle');O=pathlib.Path('/output');sys.path.insert(0,str(B/'sources/scoring/robocasa-tools'))
r=TaskRegistry();p=O/'observations.jsonl';target=O/'scores.jsonl';target.unlink(missing_ok=True)
if not p.exists():raise ValueError('Place versioned observations.jsonl in the output directory; see docs/numbering.md')
results=[];seen=set()
for line_no,line in enumerate(p.read_text().splitlines(),1):
 if not line.strip():continue
 row=json.loads(line);runtime=r.to_runtime_episode(row)
 if runtime['episode_id'] in seen:raise ValueError('duplicate episode_id')
 seen.add(runtime['episode_id']);results.append(r.public_result(runtime['episode_id'],replay_runtime(runtime)))
if not results:raise ValueError('empty observer input')
tmp=O/'scores.jsonl.partial';tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in results));os.replace(tmp,target)
print('scored',len(results),'episodes; public namespace',r.public_version)
