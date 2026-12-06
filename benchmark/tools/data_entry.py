"""Migrate episode metadata only. Preserve split membership, numeric task_index and payload paths."""
import json,pathlib,os
from task_registry import TaskRegistry
O=pathlib.Path('/output');registry=TaskRegistry();target=O/'dataset.public.jsonl';target.unlink(missing_ok=True)
rows=[];seen=set()
for line in (O/'dataset.input.jsonl').read_text().splitlines():
 if not line.strip():continue
 row=registry.dataset_record(json.loads(line))
 if row['episode_id'] in seen:raise ValueError('duplicate episode_id: use globally unique original episode identities')
 seen.add(row['episode_id']);rows.append(row)
if not rows:raise ValueError('empty dataset metadata input')
tmp=O/'dataset.public.jsonl.partial';tmp.write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in rows));os.replace(tmp,target)
print('mapped',len(rows),'episode metadata records; no payload files changed')
