"""Bind the audited Apartment historical checkpoint without rewriting its files."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from checkpoint_binding import REFERENCE_KIND, verify_checkpoint
from smoke_export import sha256

HERE = Path(__file__).resolve().parent
EXPECTED = '5cc8a920ec207e45c143aa4c69066d3891e02e2985d5f2cab48061d493a5f932'


def prepare(checkpoint, audit_path):
    root = Path(checkpoint).resolve(strict=True)
    audit = json.loads(Path(audit_path).read_text())
    if audit['checkpoint']['sha256'] != EXPECTED or sha256(root/'model.safetensors') != EXPECTED:
        raise ValueError('This adapter admits only the audited Apartment reference')
    prefix = audit['source_run'].split('/guobench/', 1)[1]+'/checkpoints/ckpt_40000/'
    originals = {Path(k).name:v for k,v in audit['files'].items() if k.startswith(prefix)}
    if set(originals) != {'run_config.json','dataset_statistics.json','joint_training_audit.json','progress.json','integrity.json'}:
        raise ValueError('Incomplete original metadata')
    for name, v in originals.items():
        if sha256(root/name) != v['sha256']:
            raise ValueError('Original metadata changed: '+name)
    repo = HERE.parents[1]
    for name, v in audit['source_files'].items():
        if sha256(repo/'benchmark/sources'/name.replace('jobs/', 'training/', 1)) != v['sha256']:
            raise ValueError('Audited source differs: '+name)
    meta_prefix = 'jobs/apartment_v3_7models_20261130/data/psi0/H01_H10_30Hz/meta/'
    info = json.loads(audit['files'][meta_prefix+'info.json']['text'])
    stats = json.loads((root/'dataset_statistics.json').read_text())
    cfg = json.loads((root/'run_config.json').read_text())
    for name, key, width in [('state','states',45),('action','action',80)]:
        for bound in ['min','max']:
            values = stats[key][bound]
            if values+[0.]*(width-len(values)) != cfg['data']['transform']['field'][name+'_'+bound]:
                raise ValueError('Checkpoint statistics disagree with training configuration')
    contract = json.loads((HERE/'contract.json').read_text())
    for field, key in [('states','state_names'),('action','action_names')]:
        if info['features'][field]['names'] != contract[key]:
            raise ValueError('Historical IO order differs')
    contract = {key:contract[key] for key in ['state_names','action_names','fps','view_state_dim','view_action_dim','model_state_dim','model_action_dim','action_horizon','reference_recipe']}
    contract.update(id='historical-apartment-v3-30hz-psi0-wbc-v1', dataset_version='Dataset.v3',
                    numbering_version='historical-training-task-ids',
                    action_semantics='motion_token64 + reordered action.wbc hands14')
    binding = dict(kind=REFERENCE_KIND, global_step=40000, contract=contract,
                   training_episodes=477, training_frames=427031,
                   metadata=dict(source_lock_sha256=sha256(HERE/'source-lock.json'),
                                 foundation_manifest_sha256=sha256(HERE/'weights/manifest.json'),
                                 audit_sha256=sha256(audit_path)),
                   files={p.name:dict(bytes=p.stat().st_size,sha256=sha256(p)) for p in sorted(root.iterdir())},
                   formal_denominator=0, initial_independence='not_fully_proven')
    target = root/'reference-binding.json'
    with target.open('x') as f:
        f.write(json.dumps(binding,indent=2)+'\n')
    verify_checkpoint(root)
    return binding


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--audit',required=True,type=Path)
    args = p.parse_args()
    prepare(args.checkpoint,args.audit)
    print('Historical checkpoint binding verified; GPU loading remains to be checked')
