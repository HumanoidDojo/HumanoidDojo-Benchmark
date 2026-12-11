"""Bind verified original specialized sources into a new private sparse tree.

Use the selected model's Conda Python. This program executes no recovered code,
imports no ML package, installs no dependency and never starts training.
"""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import sys

ROOT = Path(__file__).resolve().parent
MODELS = {'GR00T': 'groot', 'FastWAM': 'fastwam', 'pi05': 'pi05', 'XiaomiXR1': 'xiaomi', 'XR1':'xr1'}


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def overlap(a, b):
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def verified(package):
    package = Path(package).resolve(strict=True)
    manifest = json.loads((package/'provenance.json').read_text())
    if manifest.get('schema') != 'humanoiddojo-specialized-native-v4-restoration-v1':
        raise ValueError('Unsupported source provenance')
    rows, seen = [], set()
    for row in manifest['files']:
        name = PurePosixPath(row['path'])
        if name.is_absolute() or '..' in name.parts or not name.parts or row['path'] in seen:
            raise ValueError('Unsafe or duplicate source path: '+row['path'])
        seen.add(row['path'])
        path = package/str(name)
        if path.resolve(strict=True) != path or not path.is_file():
            raise ValueError('Source must be a regular file without symlink components: '+str(path))
        raw = path.read_bytes()
        if len(raw) != row['bytes'] or sha(raw) != row['sha256']:
            raise ValueError('Original source identity differs: '+row['path'])
        rows.append((row, raw))
    if len(rows) != manifest['file_count']:
        raise ValueError('Source provenance count differs')
    return manifest, rows


def selected(name, model, suite):
    parts = PurePosixPath(name).parts
    if len(parts) < 3 or parts[0] != 'source':
        return False
    slug = MODELS[model]
    # The original Real Xiaomi environment supplied the same stateful loader
    # dependency that the Dex job explicitly vendors. Keep its original source
    # available in the sparse tree instead of borrowing a foreign environment.
    if parts[1]=='dex_job' and parts[2:4]==('vendor','torchdata'):
        return model=='XiaomiXR1'
    if parts[1] == 'dependencies':
        return len(parts) > 3 and parts[2] == slug
    job = 'real_groot_job' if suite == 'real' and model == 'GR00T' else 'real_job' if suite == 'real' else 'dex_job'
    if parts[1] != job:
        return False
    if len(parts) == 3:
        # Historical queue launchers are retained in the source archive only.
        return parts[-1] != 'launch.py'
    if parts[2] in (slug, 'common'):
        return True
    if parts[2:4] == ('vendor', 'torchdata'):
        return model == 'XiaomiXR1'
    if parts[2] == 'source':
        return parts[-1] == 'input_manifest.json'
    if parts[2] == 'reference':
        if len(parts) == 4 and parts[3] == 'code_manifest.json':
            return True
        groups = {'five-finger'} if suite == 'dex' else {'gripper', 'five-finger'}
        if suite == 'real':
            groups = {'five-finger'}  # Xiaomi's original no-tactile config base.
        return len(parts) > 4 and parts[3] in groups and parts[4] in (slug, 'common')
    return False


def replace_path(value, bindings):
    prefix, path = '', value
    # Original FastWAM uses Hydra overrides containing a path after '='.
    match = re.match(r'^([+A-Za-z_][A-Za-z_0-9.+-]*=)(/.*)$', value)
    if match:
        prefix, path = match.groups()
    if not path.startswith('/'):
        return value, None
    for old in sorted(bindings, key=len, reverse=True):
        if path == old or path.startswith(old+'/'):
            return prefix+bindings[old]+path[len(old):], old
    return value, None


def bind_python(raw, filename, bindings):
    try:
        tree = ast.parse(raw, filename=filename)
    except SyntaxError as error:
        raise ValueError('Selected source is incompatible with this Python; use the model Conda interpreter: '+filename) from error
    original = copy.deepcopy(tree)
    changes, unbound = [], []

    class Bind(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                replacement, key = replace_path(node.value, bindings)
                if key is not None:
                    if replacement != node.value:
                        changes.append(dict(line=node.lineno, column=node.col_offset,
                                            old=node.value, new=replacement, binding=key))
                        return ast.copy_location(ast.Constant(value=replacement, kind=node.kind), node)
                else:
                    _, path = ('', node.value)
                    match = re.match(r'^([+A-Za-z_][A-Za-z_0-9.+-]*=)(/.*)$', path)
                    if match:
                        path = match.group(2)
                    if path.startswith('/'):
                        unbound.append(dict(line=node.lineno, value=node.value))
            return node

    bound = Bind().visit(tree)
    if not changes:
        return raw, changes, unbound
    result = (ast.unparse(ast.fix_missing_locations(bound))+'\n').encode()
    reparsed = ast.parse(result, filename=filename)
    if ast.dump(reparsed, include_attributes=False) != ast.dump(bound, include_attributes=False):
        raise ValueError('AST serialization changed non-path semantics: '+filename)
    # A second independent check: every non-string AST field remains identical.
    def mask_strings(node):
        for item in ast.walk(node):
            if isinstance(item, ast.Constant) and isinstance(item.value, str):
                item.value = '<string>'
        return ast.dump(node, include_attributes=False)
    if mask_strings(original) != mask_strings(copy.deepcopy(reparsed)):
        raise ValueError('Binding changed numeric values or algorithm structure: '+filename)
    return result, changes, unbound


def materialize(package, output, bindings, model, suite):
    if model not in MODELS or suite not in ('dex', 'tac', 'real') or (model=='XR1' and suite!='real'):
        raise ValueError('Select a recovered model and suite')
    package = Path(package).resolve(strict=True)
    output = Path(output).expanduser().resolve()
    if output.exists() or overlap(package, output):
        raise ValueError('Output must be new and disjoint from original sources')
    manifest, all_rows = verified(package)  # Verify all sources before writing.
    old_root = Path(manifest['source_root'])
    if not old_root.is_absolute():
        raise ValueError('Source root must be absolute')
    project = output/'project'
    mapping, aliases = {str(old_root): str(project)}, []
    if not isinstance(bindings, dict):
        raise ValueError('Bindings must be a JSON object of absolute prefixes')
    for old, value in bindings.items():
        if not isinstance(old, str) or not isinstance(value, str):
            raise ValueError('Bindings must map strings to strings')
        source, target = Path(old), Path(value).expanduser()
        if not source.is_absolute() or not target.is_absolute() or source == old_root or str(source) != old.rstrip('/'):
            raise ValueError('Use normalized absolute prefixes; source_root is bound automatically')
        target = target.resolve(strict=True)
        if overlap(output, target):
            raise ValueError('Resource target overlaps private output')
        if str(source) in mapping:
            raise ValueError('Duplicate normalized binding prefix: '+str(source))
        mapping[str(source)] = str(target)
        if source.is_relative_to(old_root):
            aliases.append((project/source.relative_to(old_root), target, str(source)))
    planned, outputs, edits, unresolved = [], set(), [], []
    for row, raw in all_rows:
        if not selected(row['path'], model, suite):
            continue
        original = Path(row['source'])
        if not original.is_absolute() or '..' in original.parts or not original.is_relative_to(old_root):
            raise ValueError('Selected source is outside the original source_root: '+row['source'])
        destination = project/original.relative_to(old_root)
        if destination in outputs:
            raise ValueError('Duplicate original source destination: '+str(destination))
        outputs.add(destination)
        if destination.suffix == '.py':
            bound, changes, unbound = bind_python(raw, row['path'], mapping)
            edits.extend(dict(file=destination.relative_to(output).as_posix(), **c) for c in changes)
            unresolved.extend(dict(file=destination.relative_to(output).as_posix(), **u) for u in unbound)
        else:
            bound = raw
        planned.append((destination, bound, row))
    if not planned:
        raise ValueError('No related source was selected')
    for alias, target, original in aliases:
        if any(overlap(alias, path) for path in outputs):
            raise ValueError('Resource alias would overlap original source: '+original)
        if any(alias != other and overlap(alias, other) for other, _, _ in aliases):
            raise ValueError('Resource aliases must be disjoint')
    output.mkdir(parents=True)
    records = []
    for path, raw, row in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
        records.append(dict(path=path.relative_to(output).as_posix(), source=row['source'],
                            original_sha256=row['sha256'], bound_sha256=sha(raw)))
    for alias, target, _ in aliases:
        alias.parent.mkdir(parents=True, exist_ok=True)
        alias.symlink_to(target, target_is_directory=target.is_dir())
    report = dict(schema='humanoiddojo-specialized-materialization-v1', model=model, suite=suite,
                  python=sys.version, executable=sys.executable, project=str(project),
                  source_manifest_sha256=sha((package/'provenance.json').read_bytes()),
                  bindings=mapping, files=records, changes=edits, unbound_absolute_literals=unresolved,
                  resource_aliases=[dict(path=str(a), target=str(t), original=o) for a, t, o in aliases],
                  original_sources_modified=False, source_hashes_verified=len(all_rows),
                  numerical_or_algorithm_ast_changes=False, training_started=False, gpu_validated=False,
                  limitation='Computed BASE-relative resources need the declared private aliases; unbound paths and data/model/config contracts still require review.')
    resource_file = package/'external-locks.json'
    required = []
    if resource_file.is_file():
        for row in json.loads(resource_file.read_text())['resources']:
            if model not in row['models']:
                continue
            value, _ = replace_path(row['path'], mapping)
            required.append(dict(row, bound_path=value, exists=Path(value).exists(),
                                 hash_verified=False))
    (output/'required-paths.json').write_text(json.dumps(dict(
        schema='humanoiddojo-specialized-required-paths-v1', declared_resources=required,
        unbound_absolute_literals=unresolved,
        note='Existence only, never weight/ABI acceptance. Prepared dataset views and generated caches also remain required.'),
        ensure_ascii=False, indent=2)+'\n')
    (output/'materialization.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--suite', required=True, choices=('dex', 'tac', 'real'))
    parser.add_argument('--bindings', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    try:
        row = materialize(ROOT, args.output, json.loads(args.bindings.read_text()), args.model, args.suite)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, str(error)+'\n')
    print(json.dumps(dict(output=str(args.output), files=len(row['files']), changes=len(row['changes']),
                          unbound=len(row['unbound_absolute_literals']), training_started=False), indent=2))


if __name__ == '__main__':
    main()
