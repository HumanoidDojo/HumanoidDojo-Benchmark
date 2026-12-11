"""Resolve native paths while retaining explicit legacy container defaults."""
import ast
from pathlib import Path
import types


def path(config, name, legacy):
    return Path(config.get('runtime_paths', {}).get(name) or legacy)


def scratch(config, name):
    root = path(config, 'scratch', '/tmp')/name
    return root


def load_path_relocated_module(name, source, replacements):
    """Relocate absolute path literals only; retain the accepted builder code.

    The legacy XR1 builder has module-level reads before build(). AST constants
    allow relocating paths without changing imports or numerical operations.
    """
    class Relocate(ast.NodeTransformer):
        def visit_Constant(self, node):
            if isinstance(node.value, str):
                for old, new in sorted(replacements.items(), key=lambda pair: -len(pair[0])):
                    if node.value == old or node.value.startswith(old+'/'):
                        return ast.copy_location(ast.Constant(str(new)+node.value[len(old):]), node)
            return node
    tree = Relocate().visit(ast.parse(source.read_text(), filename=str(source)))
    ast.fix_missing_locations(tree)
    module = types.ModuleType(name)
    module.__file__ = str(source)
    exec(compile(tree, str(source), 'exec'), module.__dict__)
    return module
