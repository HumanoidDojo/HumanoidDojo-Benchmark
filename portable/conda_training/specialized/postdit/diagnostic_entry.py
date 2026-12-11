"""Select an existing original diagnostic mode while keeping its fusion hooks.

The original formal entry installs post-DiT fusion then dispatches to dex_entry.
Only that final argv mode is replaced in memory; original source stays intact.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys


def diagnostic_tree(source, mode):
    if mode not in ('validate', 'loader', 'step'):
        raise ValueError('Only original validate/loader/step diagnostic modes are allowed')
    tree = ast.parse(source)
    replacements = 0
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1
                and ast.unparse(node.targets[0]) == 'sys.argv'):
            if not isinstance(node.value, ast.List):
                raise ValueError('Original final argv structure changed')
            values = node.value.elts
            index = next((i for i, value in enumerate(values)
                          if isinstance(value, ast.Constant) and value.value == '--mode'), None)
            if index is None or index + 1 != len(values) - 1:
                raise ValueError('Original final mode dispatch changed')
            if ast.unparse(values[index + 1]) != "'validate' if args.validate_only else 'train'":
                raise ValueError('Original final mode expression changed')
            values[index + 1] = ast.copy_location(ast.Constant(mode), values[index + 1])
            replacements += 1
    if replacements != 1:
        raise ValueError('Expected exactly one original final mode dispatch')
    return ast.fix_missing_locations(tree)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--model', choices=('xr1', 'psi0'), required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--mode', choices=('validate', 'loader', 'step'), required=True)
    args = parser.parse_args()
    source = args.source / 'formal_entry.py'
    original = source.read_bytes()
    tree = diagnostic_tree(original.decode(), args.mode)
    print('ORIGINAL_DIAGNOSTIC_DISPATCH', json.dumps(dict(
        source=str(source), source_sha256=hashlib.sha256(original).hexdigest(),
        mode=args.mode, original_source_modified=False,
        changes='Only final argv mode; original fusion installation and worker code retained.',
        formal_training=False, formal_first_batch=False)), flush=True)
    sys.path.insert(0, str(args.source))
    sys.argv = [str(source), '--model', args.model, '--config', str(args.config)]
    exec(compile(tree, str(source), 'exec'), {'__name__': '__main__', '__file__': str(source)})
