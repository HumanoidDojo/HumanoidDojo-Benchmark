"""Load four-task XR1 exports with explicit tactile architecture and normalization."""
import json
from pathlib import Path
from safetensors.torch import load_model

def load_export(directory, device='cpu'):
 from dex_entry import build
 p=Path(directory);cfg=json.loads((p/'config.json').read_text());model,report=build(cfg)
 missing,unexpected=load_model(model,str(p/'pretrained_model/model.safetensors'),strict=True,device='cpu')
 assert not missing and not unexpected
 metadata=json.loads((p/'data_features.json').read_text())
 if cfg['use_tactile']:
  contract=json.loads((p/'tactile_contract.json').read_text());assert contract['fps']==cfg['fps']
 else:contract=None
 return model.to(device),metadata,contract
