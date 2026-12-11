"""Explicit user-model socket adapter for distinct Wuji and gripper contracts.

The template is intentionally unimplemented. Socket validation is not evidence
that user weights were trained, strictly loaded, or passed a benchmark trial.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / 'portable/evaluation'))
from policy_api import send, receive

VARIANTS = {
    'fivefinger': dict(state_dim=72, action_dim=104, tactile_shape=[2,1,24,32],
        state_contract='wuji-body29-left20-right20-gravity3',
        action_contract='sonic64-left20-right20',
        camera_profile='wuji-training-rgb-640x480', tasks=['S01','S02','S03','S04'], protocol='native-public-wuji-stage-v1'),
    'gripper': dict(state_dim=46, action_dim=78, tactile_shape=[2,1,3,11],
        state_contract='dex3-body29-left-thumb-first7-right-thumb-first7-gravity3',
        action_contract='sonic64-left-thumb-first7-right-thumb-first7',
        camera_profile='gripper-training-rgb-640x480', tasks=['I01','H05','O03','R06'], protocol='native-public-gripper-stage-v1'),
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8<<20),b''): h.update(block)
    return h.hexdigest()


def contract(config, suite, task):
    if config.get('variant') not in VARIANTS or suite not in ('dex','tac'):
        raise ValueError('Explicit fivefinger/gripper and dex/tac contract required')
    expected=VARIANTS[config['variant']]
    if config['variant']=='gripper' and suite!='tac':
        raise ValueError('Paper Dex is Wuji; gripper belongs to the explicit Tac branch')
    for key in ('state_dim','action_dim','state_contract','action_contract','camera_profile'):
        if config.get(key)!=expected[key]: raise ValueError('User model contract differs: '+key)
    if config.get('suite')!=suite or config.get('tactile') is not (suite=='tac'):
        raise ValueError('User model suite/tactile mode differs')
    if config.get('tactile_shape')!=expected['tactile_shape']:
        raise ValueError('Complete tactile view required; never pad/crop the other hand type')
    if task not in expected['tasks'] or task not in config.get('tasks',[]):
        raise ValueError('Task not declared by the user adapter')
    horizon=config.get('horizon')
    if type(horizon) is not int or not (10 if config['variant']=='gripper' else 1)<=horizon<=256 or config.get('policy_hz')!=50:
        raise ValueError('Select explicit horizon1..256 / physical50Hz chunk schedule')
    return dict(expected, variant=config['variant'],suite=suite,tactile=suite=='tac',horizon=horizon,
                policy_hz=50,task=task,profile='Custom-wuji' if config['variant']=='fivefinger' else 'Custom-gripper',
                model='Custom',mode='queue_hold',custom_adapter=True,
                execution='custom-queue-hold-50hz' if config['variant']=='fivefinger' else 'original-collect-sync-replan10-native-timebase',schedule_scope='new_explicit_custom_model_schedule',
                actual_checkpoint_step=config.get('actual_training_step'),checkpoint_step_contract='user_declared_metadata_not_formal40000_proof')


def admit(path,suite,task):
    path=Path(path).resolve(strict=True);config=json.loads(path.read_text());spec=contract(config,suite,task)
    adapter=Path(config['adapter_file']).expanduser()
    if not adapter.is_absolute(): adapter=path.parent/adapter
    adapter=adapter.resolve(strict=True)
    if adapter.suffix!='.py' or not adapter.is_file(): raise ValueError('Select an existing user adapter Python file')
    checkpoint=Path(config['checkpoint']).expanduser()
    if not checkpoint.is_absolute():checkpoint=path.parent/checkpoint
    checkpoint=checkpoint.resolve(strict=True)
    if not checkpoint.is_dir():raise ValueError('Explicit checkpoint directory required')
    names=config.get('checkpoint_files')
    if not isinstance(names,list) or not names or len(set(names))!=len(names):raise ValueError('Explicit nonempty unique saved-file inventory required')
    files=[]
    for name in names:
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Checkpoint file escapes its root')
        file=(checkpoint/relative).resolve(strict=True)
        if not file.is_relative_to(checkpoint) or not file.is_file() or file.stat().st_size==0:raise ValueError('Saved checkpoint file missing/empty/escaped')
        files.append(dict(path=name,bytes=file.stat().st_size,sha256=sha(file)))
    step=spec['actual_checkpoint_step']
    if step is not None and (type(step) is not int or step<=0):raise ValueError('Saved training step must be positive or null')
    return dict(config_path=str(path),config_sha256=sha(path),adapter_file=str(adapter),adapter_sha256=sha(adapter),
                class_name=config.get('class_name','Adapter'),checkpoint=str(checkpoint),checkpoint_files=files,
                contract=spec,ml_imported=False,weights_loaded=False,closed_loop_accepted=False)


def observation(spec,rgb,state,tactile,presence):
    import numpy as np
    if rgb.shape!=(480,640,3) or rgb.dtype!=np.uint8:raise ValueError('Actual RGB uint8 [480,640,3] required')
    if state.shape!=(spec['state_dim'],) or state.dtype!=np.float32 or not np.isfinite(state).all():raise ValueError('Complete finite physical state required')
    if tactile.shape!=tuple(spec['tactile_shape']) or tactile.dtype!=np.float32 or not np.isfinite(tactile).all() or tactile.min()<0 or tactile.max()>1:raise ValueError('Complete normalized tactile input required')
    if presence.shape!=(2,) or presence.dtype!=np.bool_:raise ValueError('Explicit per-hand bool presence required')


def actions(spec,values):
    import numpy as np
    values=np.asarray(values)
    if values.shape!=(spec['horizon'],spec['action_dim']) or values.dtype!=np.float32 or not np.isfinite(values).all():raise ValueError('Complete finite FP32 physical action chunk required')
    return values


def serve(admission,address):
    import numpy as np
    spec=admission['contract']
    check=admit(admission['config_path'],spec['suite'],spec['task'])
    if check!=admission:raise ValueError('Adapter/checkpoint/config changed after preparation')
    definition=importlib.util.spec_from_file_location('_dojo_explicit_user_adapter',admission['adapter_file'])
    sys.path.insert(0,str(Path(admission['adapter_file']).parent))
    module=importlib.util.module_from_spec(definition);definition.loader.exec_module(module)
    adapter=getattr(module,admission['class_name'])(Path(admission['checkpoint']),spec)
    identity={k:spec[k] for k in ('profile','task','tactile','horizon','action_dim','state_dim')}
    identity.update(native_policy_source_sha256=admission['adapter_sha256'],
        checkpoint=dict(root=admission['checkpoint'],files=admission['checkpoint_files']),
        user_load_receipt=getattr(adapter,'load_receipt',None),
        weights_strictly_loaded_by_original_implementation=False,
        scope='User adapter execution; checkpoint hashes identify files but do not certify its loading implementation.')
    address=Path(address);server=socket.socket(socket.AF_UNIX,socket.SOCK_STREAM);connection=None
    try:
        server.bind(str(address));address.chmod(0o600);server.listen(1)
        (address.parent/'policy-ready.json').write_text(json.dumps(dict(status='ready',identity=identity)))
        connection,_=server.accept();request=receive(connection)
        if str(request.get('op'))!='reset' or str(request.get('protocol'))!=spec['protocol'] or str(request.get('task'))!=spec['task']:raise ValueError('User adapter reset/protocol/task mismatch')
        seed=int(request['seed']);adapter.reset(seed=seed,task=spec['task'])
        send(connection,status='READY',identity=json.dumps(identity))
        sequence=0
        while True:
            try:request=receive(connection)
            except EOFError:break
            if str(request.get('op'))!='predict' or int(request.get('sequence',-1))!=sequence:raise ValueError('Stale/out-of-order prediction rejected')
            rgb,state,tactile=request['rgb'],request['state'],request['tactile']
            presence=request.get('presence')
            if presence is None and spec['variant']=='fivefinger':presence=np.ones(2,dtype=bool)
            if presence is None:raise ValueError('Gripper requires explicit actual two-hand presence')
            observation(spec,rgb,state,tactile,presence)
            value=adapter.predict(rgb=rgb,state=state,tactile=tactile if spec['tactile'] else None,
                                  presence=presence,seed=seed,task=spec['task'])
            send(connection,sequence=sequence,actions=actions(spec,value));sequence+=1
    except BaseException as error:
        if connection is not None:
            try:send(connection,error=type(error).__name__+': '+str(error))
            except OSError:pass
        raise
    finally:
        if connection is not None:connection.close()
        server.close()
        if address.exists():address.unlink()


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--suite',choices=('dex','tac'),required=True);p.add_argument('--task',required=True)
    p.add_argument('--socket',type=Path,required=True);a=p.parse_args()
    serve(admit(a.config,a.suite,a.task),a.socket)


if __name__=='__main__':main()
