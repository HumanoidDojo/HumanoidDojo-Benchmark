"""Explicit private episode/frame guard bindings for complete-episode checks."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path


def contract(root,fps,tasks):
    path=Path(__file__).resolve().parents[2]/'smoke_data.py'
    spec=importlib.util.spec_from_file_location('_complete_episode_contract',path)
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    return helper.collection_contract(root,fps,tasks)


def bind(text,model,selection,variant='fivefinger'):
    if selection['episodes']!=10 or [r['episodes']for r in selection['tasks']]!=[3,3,2,2]:
        raise ValueError('Exactly ten complete episodes across four native tasks required')
    replacements=({"len(ds.episodes) == 200":"len(ds.episodes) == 10"} if model=='XR1' else {
        "info['fps'] == fps and info['total_episodes'] == 50":
        "info['fps'] == fps and info['total_episodes'] == [3, 3, 2, 2][list(cfg.data.train_repo_ids).index(repo)]"})
    if model=='XR1' and variant=='fivefinger':
        replacements["ds.fps == 50 and len(ds) == 231618 and (cfg['horizon'] == 30) and (cfg['effective_batch_size'] == 128)"]=(
            f"ds.fps == 50 and len(ds) == {selection['frames']} and cfg['horizon'] == 30 and cfg['effective_batch_size'] == 128")
    tree=ast.parse(text);changes=[]
    for node in ast.walk(tree):
        if isinstance(node,ast.Assert):
            previous=ast.unparse(node.test)
            if previous in replacements:
                node.test=ast.parse(replacements[previous],mode='eval').body
                changes.append(dict(old=previous,new=replacements[previous]))
    if len(changes)!=len(replacements):raise ValueError('Original private data guard contexts changed')
    result=ast.unparse(tree)+'\n';compile(result,'<complete-ten-episode-data-guards>','exec')
    return result,dict(model=model,variant=variant,episodes=10,frames=selection['frames'],changes=changes,
        before_sha256=hashlib.sha256(text.encode()).hexdigest(),after_sha256=hashlib.sha256(result.encode()).hexdigest(),
        model_loss_optimizer_scheduler_sampler_or_rng_changed=False,original_source_modified=False)


def apply(source,model,selection,variant='fivefinger'):
    slug='xr1' if model=='XR1' else 'psi';path=Path(source)/f'overlay/{slug}/dex_entry.py'
    result,receipt=bind(path.read_text(),model,selection,variant);path.write_text(result)
    (Path(source).parent/'smoke-data-binding.json').write_text(json.dumps(receipt,indent=2)+'\n')
    return receipt
