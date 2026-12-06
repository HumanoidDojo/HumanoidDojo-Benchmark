"""Explicit AIHC site contract; scheduler container + read-only PFS + private network."""
import os
from pathlib import Path
import sys


def validate():
    if os.environ.get('DOJO_CLUSTER_ROOT') != '/runtime-rootfs':
        raise RuntimeError('Explicit cluster runtime root required')
    if not sys.flags.isolated or Path(sys.prefix) != Path('/runtime-rootfs/usr/local'):
        raise RuntimeError('Python did not come from the frozen runtime filesystem')
    if not Path(sys.executable).resolve().is_relative_to('/runtime-rootfs/usr/local'):
        raise RuntimeError('Unexpected Python executable')
    for path in sys.path:
        if path and not any(Path(path).resolve().is_relative_to(base)
                            for base in ['/runtime-rootfs/usr/local', '/repo']):
            raise RuntimeError('External Python search path: '+path)
    for path in ['/pfs', '/gaozt-test1', '/mnt/pfs', '/home/wbc']:
        if Path(path).exists():
            raise RuntimeError('Broad original machine directory is visible: '+path)
    mounts = {line.split()[4]: line.split()[5].split(',')
              for line in Path('/proc/self/mountinfo').read_text().splitlines()}
    for path in ['/runtime-rootfs', '/repo', '/data', '/weights', '/clip', '/dojo-control']:
        if 'ro' not in mounts.get(path, []):
            raise RuntimeError('Read-only resource mount missing: '+path)
    if 'rw' not in mounts.get('/output', []):
        raise RuntimeError('Writable output mount missing')
    interfaces = sorted(line.split(':', 1)[0].strip()
                        for line in Path('/proc/self/net/dev').read_text().splitlines() if ':' in line)
    if interfaces != ['lo']:
        raise RuntimeError('Network namespace has external interfaces: '+str(interfaces))
    return dict(runtime_root='/runtime-rootfs', python_prefix=sys.prefix,
                python_isolated=True, network_interfaces=interfaces,
                mounts={p: mounts[p] for p in ['/runtime-rootfs', '/repo', '/data', '/weights', '/clip', '/output', '/dojo-control']},
                root_policy='ephemeral scheduler container root; resource mounts read-only',
                system_libraries='pinned outer job image; Python and packages from frozen exported runtime')
