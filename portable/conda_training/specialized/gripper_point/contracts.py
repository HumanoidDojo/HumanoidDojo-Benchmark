"""Added Dex3 data contract; retain all recorded66 contact-depth values."""
import hashlib
import json
from pathlib import Path

TASKS=('H05','I01','O03','R06')


def read(path):return json.loads(Path(path).read_text())


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tactile_contract(path,fps):
    import numpy as np
    c=read(path)
    if c['schema']!='dex3_margin_aware_contact_depth_v1' or c['shape']!=[2,1,3,11] or c['flat_shape']!=[66] or c['fps']!=fps:
        raise ValueError('Expected original Dex3 point66 contact-depth contract at selected fps')
    if c['side_order']!=['left','right'] or c['d_max_m']!=.015 or c['force_input'] is not False:
        raise ValueError('Dex3 contact depth must not be reinterpreted as force')
    if c['preprocessing']['operation']!='identity' or c['preprocessing']['repeat_normalization'] is not False:
        raise ValueError('Original depth normalization must be applied only once')
    valid=np.asarray(c['valid_mask'],dtype=bool)
    if valid.shape!=(2,3,11):raise ValueError('Invalid Dex3 taxel availability mask')
    return c


def validate_touch(values,contract):
    import numpy as np
    values=np.asarray(values)
    if values.dtype!=np.float32 or values.size!=66:
        raise ValueError('Expected exactly66 float32 recorded Dex3 taxels')
    values=values.reshape(2,1,3,11)
    valid=np.asarray(contract['valid_mask'],dtype=bool)
    if not np.isfinite(values).all() or (values<0).any() or (values>1).any() or (values[:,0][~valid]!=0).any():
        raise ValueError('Invalid recorded native Dex3 contact depths')
    return values.copy()


def sources(root,fps):
    # This module is copied to a private runtime; bind the checked selection in
    # run.py before copying rather than importing a guessed external location.
    selection=None
    if (Path(root)/'smoke-selection.json').is_file():
        selection=read(Path(root)/'smoke-selection.json')
        if (selection.get('kind'),selection.get('episodes'),selection.get('fps'),selection.get('formal_dataset'))!=('collection',10,fps,False) or [r['task']for r in selection['tasks']]!=list(TASKS) or [r['episodes']for r in selection['tasks']]!=[3,3,2,2]:
            raise ValueError('Explicit ten-episode four-task gripper collection required')
    roots=[Path(root)/task/f'{fps}hz' for task in TASKS];contracts=[];frames=0
    for i,path in enumerate(roots):
        info=read(path/'meta/info.json')
        if info['fps']!=fps or info['codebase_version']!='v2.1' or info['total_episodes']!=(selection['tasks'][i]['episodes'] if selection else 50) or info['features']['observation.state']['shape']!=[46] or info['features']['action']['shape']!=[78]:
            raise ValueError('Added gripper recipe requires four existing50episode state46/action78 recordings')
        feature=info['features']['observation.tactile.tacmap']
        if feature['shape']!=[66] or feature['dtype']!='float32':raise ValueError('Actual recorded point66 tactile column is required')
        contract=path/'meta/tactile_contract.json';tactile_contract(contract,fps)
        contracts.append(contract);frames+=info['total_frames']
    if len({sha(path) for path in contracts})!=1:raise ValueError('Four task contracts must be byte-identical')
    return roots,contracts[0],frames
