"""Admit diagnostic exports or explicitly bound historical reference checkpoints."""
import json
from pathlib import Path
from smoke_export import sha256, verify_export

HERE = Path(__file__).resolve().parent
REFERENCE_KIND = 'historical-40000-step-reference-not-current-v4-baseline'


def verify_checkpoint(root):
    root = Path(root).resolve(strict=True)
    if not (root/'reference-binding.json').exists():
        return verify_export(root)
    binding = root/'reference-binding.json'
    if binding.is_symlink():
        raise ValueError('Symlink binding forbidden')
    info = json.loads(binding.read_text())
    if info['kind'] != REFERENCE_KIND or info['global_step'] != 40000:
        raise ValueError('Unsupported reference checkpoint')
    if {p.name for p in root.iterdir()} != set(info['files']) | {'reference-binding.json'}:
        raise ValueError('Reference checkpoint file set differs')
    for name, expected in info['files'].items():
        p = root/name
        if Path(name).name != name or p.is_symlink() or not p.is_file():
            raise ValueError('Invalid reference file')
        if p.stat().st_size != expected['bytes'] or sha256(p) != expected['sha256']:
            raise ValueError('Reference checksum mismatch: '+name)
    original = json.loads((root/'integrity.json').read_text())
    progress = json.loads((root/'progress.json').read_text())
    if original['step'] != 40000 or progress['global_step'] != 40000 or progress['target_steps'] != 40000:
        raise ValueError('Incomplete historical training')
    if original['files']['model.safetensors'] != info['files']['model.safetensors']:
        raise ValueError('Original weight identity differs')
    current = json.loads((HERE/'contract.json').read_text())
    for key in ['state_names', 'action_names', 'fps']:
        if info['contract'][key] != current[key]:
            raise ValueError('Historical IO contract differs: '+key)
    if info['metadata']['source_lock_sha256'] != sha256(HERE/'source-lock.json'):
        raise ValueError('Archived source version differs')
    if info['metadata']['foundation_manifest_sha256'] != sha256(HERE/'weights/manifest.json'):
        raise ValueError('Foundation version differs')
    return info


def binding_sha256(root):
    root = Path(root)
    return sha256(root/('reference-binding.json' if (root/'reference-binding.json').exists() else 'integrity.json'))
