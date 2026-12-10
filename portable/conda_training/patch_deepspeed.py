"""Apply the accepted, hash-guarded DeepSpeed optional-compiler compatibility patch."""
import argparse
import hashlib
import json
from pathlib import Path
import sysconfig


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--receipt', type=Path, required=True)
    a = p.parse_args()
    path = Path(sysconfig.get_paths()['purelib']) / 'deepspeed/git_version_info.py'
    before = path.read_bytes()
    expected = '21994f770dc83b92e248943910240154d9c88fd4cbddecf3f841187d2479e1a8'
    old = '    op_compatible = builder.is_compatible()'
    new = '    try:\n        op_compatible = builder.is_compatible()\n    except MissingCUDAException:\n        op_compatible = False'
    text = before.decode()
    if new in text:
        return  # Already patched in a copied validated prefix.
    if hashlib.sha256(before).hexdigest() != expected or text.count(old) != 1:
        raise ValueError('Unexpected DeepSpeed 0.17.6 source; refusing to patch')
    text = text.replace('compatible_ops = dict.fromkeys(ALL_OPS.keys(), False)',
                        'from .ops.op_builder.builder import MissingCUDAException\n\ncompatible_ops = dict.fromkeys(ALL_OPS.keys(), False)').replace(old, new)
    path.write_text(text)
    a.receipt.write_text(json.dumps({'before_sha256': expected,
        'after_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}, indent=2) + '\n')


if __name__ == '__main__':
    main()
