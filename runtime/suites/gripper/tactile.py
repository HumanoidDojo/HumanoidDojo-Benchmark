"""Path-only binding to the original R06 read-only contact-depth66 observer.

No model construction, resets, mj_forward, contact recomputation or control
writes occur here. The original method consumes the current physical solution.
"""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def verified_reference():
    folder = HERE / 'reference'
    manifest = json.loads((folder / 'provenance.json').read_text())
    if {row['path'] for row in manifest['files']} != {
            'frozen_scene.py', 'g1_tactile.py', 'g1_taxel_layout.py', 'tactile_layout.json',
            'sampled_archive.py', 'trajectory_archive.py', 'training_info.json'}:
        raise ValueError('Incomplete original contact-depth source inventory')
    if {row['path'] for row in manifest.get('derived_bindings',[])}!={'training_state_binding.json'}:
        raise ValueError('Explicit original training metadata binding is missing')
    for row in manifest['files']+manifest['derived_bindings']:
        path = folder / row['path']
        if path.is_symlink() or not path.is_file():
            raise ValueError('Original contact-depth source must be a regular file')
        raw = path.read_bytes()
        if len(raw) != row['bytes'] or hashlib.sha256(raw).hexdigest() != row['sha256']:
            raise ValueError('Original contact-depth source differs: ' + row['path'])
    return folder, manifest


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ContactDepth66:
    """Return all 33 left + 33 right values in the original [2,1,3,11] view."""
    def __init__(self, model, data):
        import numpy as np
        folder, self.provenance = verified_reference()
        layout = json.loads((folder / 'tactile_layout.json').read_text())
        helper = _module('_gripper_original_taxel_layout', folder / 'g1_taxel_layout.py')
        missing = object()
        previous = sys.modules.get('g1_taxel_layout', missing)
        sys.modules['g1_taxel_layout'] = helper
        try:
            tactile = _module('_gripper_original_tactile', folder / 'g1_tactile.py')
        finally:
            if previous is missing:
                sys.modules.pop('g1_taxel_layout', None)
            else:
                sys.modules['g1_taxel_layout'] = previous
        # These are the exact two path/data bindings made by FrozenScene.__init__.
        tactile.load_layout = lambda: layout
        tactile.taxels = lambda: layout['taxels']
        sensor = tactile.SimTaxels(model, data, virtual_mounts=True)
        if sensor.valid.shape != (66,) or not sensor.valid.all():
            raise ValueError('Every original left/right contact taxel must be available')
        self.presence = np.array([sensor.valid[:33].all(), sensor.valid[33:].all()], dtype=bool)
        self.layout_id = layout['layout_id']
        self.target = SimpleNamespace(model=model, data=data, sensor=sensor,
                                     isrobot=np.array([model.body(i).name.startswith('g1_')
                                                       for i in range(model.nbody)]))
        tree = ast.parse((folder / 'frozen_scene.py').read_text())
        scene = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'FrozenScene')
        function = next(node for node in scene.body if isinstance(node, ast.FunctionDef) and node.name == 'refresh_tactile')
        namespace = {'np': np}
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(folder / 'frozen_scene.py'), 'exec'), namespace)
        self.original_refresh = namespace['refresh_tactile']

    def sample(self):
        import numpy as np
        self.original_refresh(self.target)
        values = self.target.tactile
        if values.shape != (2, 1, 3, 11) or values.dtype != np.float32:
            raise ValueError('Original contact-depth66 shape/dtype changed')
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ValueError('Original normalized contact-depth66 is invalid')
        return values.copy(), self.presence.copy()
