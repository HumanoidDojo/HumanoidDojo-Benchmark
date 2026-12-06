"""Reject changed checkpoint identities without allocating a GPU or model tensors."""
import copy
import json
from pathlib import Path
import sys
import tempfile
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from checkpoint_binding import verify_checkpoint,REFERENCE_KIND,HERE
from smoke_export import sha256


def run():
    checks=[]
    with tempfile.TemporaryDirectory() as td:
        r=Path(td)
        (r/'model.safetensors').write_bytes(b'guard-test-payload-not-model-tensors')
        item={'bytes':(r/'model.safetensors').stat().st_size,'sha256':sha256(r/'model.safetensors')}
        (r/'integrity.json').write_text(json.dumps({'step':40000,'files':{'model.safetensors':item}}))
        (r/'progress.json').write_text(json.dumps({'global_step':40000,'target_steps':40000}))
        v=dict(kind=REFERENCE_KIND,global_step=40000,contract=json.loads((HERE/'contract.json').read_text()),metadata={'source_lock_sha256':sha256(HERE/'source-lock.json'),'foundation_manifest_sha256':sha256(HERE/'weights/manifest.json')},files={q.name:{'bytes':q.stat().st_size,'sha256':sha256(q)} for q in r.iterdir()})
        def write(x):(r/'reference-binding.json').write_text(json.dumps(x))
        write(v);verify_checkpoint(r);checks.append('valid_bound_file_set')
        for label,change in [('wrong_step',lambda x:x.update(global_step=50)),('wrong_joint_order',lambda x:x['contract']['state_names'].reverse()),('wrong_source',lambda x:x['metadata'].update(source_lock_sha256='0'*64)),('path_traversal',lambda x:x['files'].update({'../escape':item}))]:
            x=copy.deepcopy(v);change(x);write(x)
            try:verify_checkpoint(r)
            except (ValueError,FileNotFoundError):checks.append(label+'_rejected')
            else:raise AssertionError(label)
        write(v);(r/'model.safetensors').write_bytes(b'changed')
        try:verify_checkpoint(r)
        except ValueError:checks.append('changed_weight_rejected')
        else:raise AssertionError('changed weight accepted')
    return dict(status='passed',checks=checks,scope='CPU binding guards; not tensor or GPU validation')


if __name__=='__main__':
    result=run();print(json.dumps(result,indent=2))
    if len(sys.argv)==2:Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+'\n')
