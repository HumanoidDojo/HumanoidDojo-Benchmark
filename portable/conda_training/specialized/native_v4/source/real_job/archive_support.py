"""Checkpoint RAM staging with verified, durable Baidu PFS copies at every 5k."""
from pathlib import Path
import json
import os
import time
from common import BASE,write

CONTROL=BASE/'jobs/dex_bench2dex_v4_16runs_20261205'


def archive_checkpoint(directory,step,kind='state',wait=False):
    ident=os.environ.get('GB_ARCHIVE_ID')
    if not ident:return
    directory=Path(directory)
    name='ckpt_'+ident.replace('-','_')+'_'+str(step)+'_'+kind
    model=os.environ['GB_ARCHIVE_MODEL'];group=os.environ['GB_ARCHIVE_GROUP'];runid=os.environ['GB_ARCHIVE_RUN_ID']
    destination='archives/'+model+'/'+group+'/'+runid+'/'+kind+'/step-%08d'%step
    if kind=='weights':item=dict(source=str(directory),destination=destination+'/'+directory.name)
    else:
        item=dict(source=str(directory),destination=destination)
        if kind=='final_run':item['exclude']=['checkpoints','cache','input_view','jax_cache','triton_cache']
    write(CONTROL/'transfer_specs'/(name+'.json'),dict(items=[item]))
    request=dict(name=name,source_port=int(os.environ['GB_HOST_PORT']),source_user=os.environ.get('GB_SSH_USER','root'),source_path=str(directory),destination=destination,step=int(step),id=ident,kind=kind,created_unix=time.time())
    write(CONTROL/'archive_requests'/(name+'.json'),request)
    if step>=5000 and not wait:
        print('PFS_ARCHIVE_QUEUED',step,name,flush=True)
        return request
    if step>=5000:
        ack=CONTROL/'archive_acks'/(name+'.json')
        started=time.monotonic()
        while not ack.exists():
            if kind!='final_run' and time.monotonic()-started>7200:raise TimeoutError('Checkpoint remains staged; PFS archive acknowledgement missing: '+name)
            time.sleep(2)
        proof=json.loads(ack.read_text());assert proof['passed'] and proof['name']==name
        print('DURABLE_PFS_CHECKPOINT',step,proof['location'],flush=True)
