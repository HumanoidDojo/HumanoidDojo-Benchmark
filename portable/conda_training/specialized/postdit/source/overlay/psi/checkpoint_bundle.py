"""Checkpoint-local preprocessing assets, supports tactile/no-tactile and both rates."""
import hashlib,json,shutil
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write_assets(destination,cfg):
 d=Path(destination);names=['stats.json','run_config.json'];shutil.copy2(cfg.data.transform.field.stat_path,d/'stats.json');fps=int(cfg.data.train_repo_ids[0].split('/')[-1][:-2])
 if cfg.model.use_tactile:
  shutil.copy2(cfg.data.transform.repack.tactile_contract_path,d/'tactile_contract.json');names.append('tactile_contract.json')
 (d/'run_config.json').write_text(cfg.model_dump_json(indent=2))
 (d/'assets.json').write_text(json.dumps(dict(schema='psi0_wuji_fourtask_checkpoint_v1',files={n:sha(d/n) for n in names},fps=fps,action_dim=104,state_dim=72,horizon=64),indent=2))
def load_config(checkpoint):
 from dex_entry import load_config as parse
 p=Path(checkpoint);manifest=json.loads((p/'assets.json').read_text())
 for n,h in manifest['files'].items():
  if sha(p/n)!=h:raise ValueError('Checkpoint asset hash mismatch: '+n)
 # Parse first then rebind assets to avoid mutating checkpoint files.
 v=json.loads((p/'run_config.json').read_text());v['data']['transform']['field']['stat_path']=str(p/'stats.json')
 if v['model']['use_tactile']:
  from psi.config.train.finetune_wuji20_tactile_psi0_config import DynamicLaunchConfig
  v['data']['transform']['repack']['tactile_contract_path']=str(p/'tactile_contract.json')
 else:
  from psi.config.train.finetune_wuji20_psi0_config import DynamicLaunchConfig
 return DynamicLaunchConfig.model_validate(v)
