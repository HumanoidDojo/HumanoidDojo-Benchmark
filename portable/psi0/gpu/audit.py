"""Import provenance and real model-input validation without GPU allocation."""
import importlib
import importlib.metadata
import json
from pathlib import Path
import sys


def write(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def environment(output):
    modules = {}
    for name in ['torch','torchvision','transformers','accelerate','lerobot','flash_attn','datasets','av','psi']:
        mod = importlib.import_module(name)
        path = Path(mod.__file__).resolve()
        if sys.prefix not in {'/usr/local', '/runtime-rootfs/usr/local'}:
            raise RuntimeError('Unexpected Python runtime prefix: '+sys.prefix)
        expected = Path('/repo/benchmark/sources/models/Psi0') if name == 'psi' else Path(sys.prefix)/'lib/python3.11/site-packages'
        if not path.is_relative_to(expected):
            raise RuntimeError(f'{name} imported from an unexpected location: {path}')
        modules[name] = dict(file=str(path),version=getattr(mod,'__version__',None))
    write(output/'environment.json',dict(status='passed',python=sys.version,
          isolated=bool(sys.flags.isolated),modules=modules,
          packages=sorted([dict(name=d.metadata['Name'],version=d.version) for d in importlib.metadata.distributions()],key=lambda d:d['name'].lower()),
          scope='module import and provenance; no GPU tensor operation'))


def validate_data(cfg, output):
    import numpy as np
    from transformers import AutoProcessor
    processor = AutoProcessor.from_pretrained('/weights',local_files_only=True)
    dataset = cfg.data(split='train',transform_kwargs={'vlm_processor':processor,'no_aug':True})
    frames = []
    for idx in sorted({0,len(dataset)//2,len(dataset)-1}):
        item = dataset[idx]
        shapes = {}
        for key,expected in [('states',(1,45)),('actions',(30,80)),('actions_mask',(30,80))]:
            value = np.asarray(item[key])
            if value.shape != expected or not np.isfinite(value).all():
                raise ValueError('Invalid model input '+key)
            shapes[key] = list(value.shape)
        if len(item['observations']) != 1 or item['observations'][0].size != (320,240):
            raise ValueError('Invalid transformed image')
        if 'pixel_values' not in item or 'input_ids' not in item:
            raise ValueError('VLM processor did not produce inputs')
        frames.append(dict(index=idx,shapes=shapes,image_size=[320,240],
                           input_ids_shape=list(item['input_ids'].shape),pixel_values_shape=list(item['pixel_values'].shape)))
    write(output/'data-validation.json',dict(status='passed',total_frames=len(dataset),sampled_frames=frames,
          scope='real LeRobot loading, video decode, normalization, padding and VLM preprocessing; no GPU training'))
