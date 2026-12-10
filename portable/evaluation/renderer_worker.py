"""Use the accepted renderer with an explicit full40 scene root and local caches.

The source renderer and source scene bundle remain unchanged. Only resource
path resolution and cache destinations change in this in-memory overlay.
"""
import argparse
import json
from pathlib import Path
import sys
import types

sys.path.insert(0, str(Path(__file__).parent))
from core import read, write, sha


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--request', type=Path, required=True)
    args = parser.parse_args()
    request = read(args.request)
    service = Path(request['service_dir'])
    original = service/'figure_renderer_optimized.py'
    source = original.read_text()
    needle = "                if key.endswith('cfgFilePath') and not Path(value).is_file():"
    if source.count(needle) != 1:
        raise ValueError('Unsupported reference renderer profile loader')
    source = source.replace(needle,
        "                if key.endswith('cfgFilePath') and not Path(value).is_absolute():\n"
        "                    value = str((ROOT / value).resolve())\n" + needle)
    for old, new in (("str(ROOT/'cache/isaac')", "str(args.output/'cache/isaac')"),
                     ("str(ROOT/'cache/isaac-data')", "str(args.output/'cache/isaac-data')")):
        if source.count(old) != 1:
            raise ValueError('Unsupported reference renderer cache loader')
        source = source.replace(old, new)
    module = types.ModuleType('evaluation_original_renderer')
    module.__file__ = str(original)
    sys.path[:0] = [str(service), request['batch_dir']]
    exec(compile(source, str(original), 'exec'), module.__dict__)
    module.ROOT = Path(request['scene_bundle'])
    output = Path(request['renderer_output'])
    write(output/'overlay.json', dict(source=str(original), source_sha256=sha(original),
          changes=['full40 resource root', 'absolute color-management profile resolution', 'per-run cache paths'],
          physics_changed=False, scene_assets_changed=False))
    sys.argv = [str(original), '--socket', request['render_socket'], '--output', str(output),
                '--gpu', str(request['gpu']), '--batch-dir', request['batch_dir'],
                '--assets-manifest', request['assets_manifest']]
    module.main()


if __name__ == '__main__':
    main()
