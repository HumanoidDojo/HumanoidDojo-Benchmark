"""Verify exact original Wuji inference source and bind its resource topology.

Only source identity and explicit local paths are handled here. No model import,
weight load, CUDA initialization, download or policy mathematics is performed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
ALIASES = {'XR1':'xr1', 'Psi0':'psi0'}


def verified(model):
    if model not in ALIASES:
        raise ValueError('Select original XR1 or Psi0 Wuji inference source')
    prefix = ALIASES[model]
    manifest = json.loads((HERE/'provenance.json').read_text())
    rows = [row for row in manifest['files'] if Path(row['path']).parts[0] == prefix]
    if not rows:
        raise ValueError('Original inference source inventory is empty')
    for row in rows:
        relative = Path(row['path'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe inference source path')
        path = HERE/relative
        if path.is_symlink() or not path.is_file():
            raise ValueError('Expected a regular original inference source file')
        data = path.read_bytes()
        if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
            raise ValueError('Original inference source SHA mismatch: '+row['path'])
    return HERE/prefix, rows


def prepare(model, processor, output, variant='profile'):
    source, rows = verified(model)
    processor = Path(processor).resolve(strict=True)
    if not processor.is_dir() or not (processor/'tokenizer_config.json').is_file() or not (processor/'config.json').is_file():
        raise ValueError('Provide the actual original model processor/tokenizer directory')
    output = Path(output).resolve()
    if output.exists() or any(output.is_relative_to(path) or path.is_relative_to(output) for path in (HERE, processor)):
        raise ValueError('Use a new disjoint private resource directory')
    if variant not in ('profile','postdit') or (variant=='postdit' and model!='Psi0'):
        raise ValueError('The separate postdit source version is only for Psi0')
    extension=None
    if variant=='postdit':
        extension=json.loads((HERE/'postdit_extension/provenance.json').read_text())
        for row in extension['files']:
            path=HERE/'postdit_extension'/row['path'];data=path.read_bytes()
            if len(data)!=row['bytes'] or hashlib.sha256(data).hexdigest()!=row['sha256']:
                raise ValueError('Original post-DiT extension source identity differs')
    output.mkdir(parents=True)
    if extension:
        shutil.copytree(source,output/'code')
        shutil.copyfile(HERE/'postdit_extension/psi0.py',output/'code/psi/models/psi0.py')
        shutil.copyfile(HERE/'postdit_extension/bench2dex_fusion.py',output/'code/bench2dex_fusion.py')
    else:
        (output/'code').symlink_to(source, target_is_directory=True)
    (output/'processor').symlink_to(processor, target_is_directory=True)
    receipt = dict(model=model, profile=model+'-wuji', source_version=variant,
        code=str((output/'code').resolve()), processor=str(processor),
        resource_root=str(output), original_files_verified=len(rows),
        source_provenance_sha256=hashlib.sha256((HERE/'provenance.json').read_bytes()).hexdigest(),
        source_files_modified=False, private_original_postdit_version=extension,
        model_dir_supplied_separately=True,
        gpu_used=False, neural_weights_loaded=False, neural_inference_verified=False,
        scope='Original profile code/processor path topology only. Model export and actual-step/architecture admission remain separate.')
    (output/'source-binding.json').write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=ALIASES, required=True)
    parser.add_argument('--processor', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--variant', choices=['profile','postdit'], default='profile')
    args = parser.parse_args()
    print(json.dumps(prepare(args.model, args.processor, args.output,args.variant)))
