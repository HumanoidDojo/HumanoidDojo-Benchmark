"""Read-only identity audit of the original Beijing/Open-X XR1 Real46 run."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct


def identity(path):
    return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--repository',type=Path,required=True);p.add_argument('--native-provenance',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    run=a.project/'alt/XR-1/real_priority_machingV2_20261205/q-real-1d952ee7e0b6-r04'
    files={name:identity(run/name) for name in ('result.json','effective_config.json','final_model/input_contract.json','final_model/config.json','final_model/normalization.json')}
    result=json.loads((run/'result.json').read_text());contract=json.loads((run/'final_model/input_contract.json').read_text())
    if result['step']!=40000 or not result['passed'] or contract['model']!='BeijingXR1' or contract['state']!=46 or contract['action']!=78 or contract['fps']!=30 or contract['horizon']!=30:
        raise ValueError('Original XR1 Real baseline identity differs')
    selected=[]
    for row in json.loads(a.native_provenance.read_text())['files']:
        if row['path'] in ('source/real_job/common.py','source/real_job/xr1/train.py','source/real_job/xr1/native/h01_data.py','source/real_job/xr1/native/h01_training.py'):
            actual=identity(Path(row['source']));actual['matches_restored_pin']=actual['sha256']==row['sha256'];selected.append(actual)
    shared=[];prefix='benchmark/sources/models/XR-1/source/'
    for row in json.loads((a.repository/'policies/XR1/source-files.json').read_text()):
        if row['path'].startswith(prefix):
            path=a.project/'models/XR-1/source'/row['path'].removeprefix(prefix);actual=identity(path)
            actual['matches_archived_source']=actual['sha256']==row['sha256'];shared.append(actual)
    for row in json.loads((a.repository/'portable/xr1/source-supplement.json').read_text())['files']:
        path=a.project/'models/XR-1/source'/row['path'];actual=identity(path);actual['matches_archived_source']=actual['sha256']==row['sha256'];shared.append(actual)
    checkpoint=run/'final_model/model.safetensors'
    with checkpoint.open('rb') as f:
        length=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(length))
    header.pop('__metadata__',None)
    shapes={name:dict(shape=value['shape'],dtype=value['dtype']) for name,value in header.items() if name in ('stage2_model.state_proj.weight','stage2_model.action_in_proj.weight','stage2_model.action_out_proj.weight','stage2_model.action_out_proj.bias')}
    report=dict(passed=all(row['matches_restored_pin'] for row in selected) and all(row['matches_archived_source'] for row in shared),
        correction='Original native-v4 BeijingXR1=Open-X-Humanoid XR1 Real46 has a complete existing40000 baseline. The added43dim recipe has no same-recipe baseline and remains an optional extension.',
        run=str(run),result=result,input_contract=contract,files=files,native_sources=selected,
        shared_archived_source_count=len(shared),shared_archived_source_mismatches=[row for row in shared if not row['matches_archived_source']],
        checkpoint=dict(path=str(checkpoint),bytes=checkpoint.stat().st_size,tensor_count=len(header),dtype_counts=dict(Counter(v['dtype'] for v in header.values())),projection_shapes=shapes),
        gpu_used=False,weights_payload_loaded=False,neural_forward=False,existing_checkpoint_not_fresh_training=True)
    a.output.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(passed=report['passed'],report=str(a.output),shared_sources=len(shared),mismatches=len(report['shared_archived_source_mismatches']))))
