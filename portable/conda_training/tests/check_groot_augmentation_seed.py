"""CPU diagnostic for the original GR00T augmentation's global RNG handling."""
import argparse
import hashlib
import importlib.util
import json
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True, help='Previous diagnostic containing exact native arguments')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import albumentations
    import av
    import numpy as np
    import torch
    spec = importlib.util.spec_from_file_location('native_groot_augmentations', args.source)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    with av.open(str(args.video)) as video:
        frame = next(video.decode(video=0)).to_ndarray(format='rgb24')
    reference = json.loads(args.reference.read_text())
    outputs = []
    for _ in range(3):
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        train, _ = native.build_image_transformations_albumentations(**reference['arguments'])
        result = train(image=frame)['image']
        outputs.append({'sha256': hashlib.sha256(result.tobytes()).hexdigest(), 'shape': list(result.shape)})
    report = dict(reference, outputs=outputs, source=str(args.source),
                  source_sha256=hashlib.sha256(args.source.read_bytes()).hexdigest(), video=str(args.video),
                  reference_sha256=hashlib.sha256(args.reference.read_bytes()).hexdigest(),
                  input_frame_sha256=hashlib.sha256(frame.tobytes()).hexdigest(),
                  albumentations=albumentations.__version__, all_exact_equal=len({row['sha256'] for row in outputs}) == 1)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
