"""Check actual DDS library loading under an inherited ROS environment, no GPU/DDS sockets."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from g1_sonic_demo import DEFAULT_ROOT, sonic_process_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sonic-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path,
                        default=Path(__file__).parent/'g1-sonic-dds-runtime-validation.json')
    args = parser.parse_args()
    inherited = dict(os.environ)
    # Explicitly reproduce the ROS environment that caused the C++ assertion.
    inherited['LD_LIBRARY_PATH'] = '/opt/ros/humble/lib/x86_64-linux-gnu:/opt/ros/humble/lib:'+inherited.get('LD_LIBRARY_PATH', '')
    inherited['CYCLONEDDS_URI'] = '<CycloneDDS><Domain><General><Interfaces><NetworkInterface address="192.168.123.123"/></Interfaces></General></Domain></CycloneDDS>'
    inherited['CYCLONEDDS_HOME'] = '/opt/ros/humble'
    before = inherited.copy()
    fixed = sonic_process_environment(args.sonic_root, inherited)
    assert inherited == before, 'Parent environment was mutated'
    assert 'CYCLONEDDS_URI' not in fixed and 'CYCLONEDDS_HOME' not in fixed
    directory = Path(fixed['LD_LIBRARY_PATH'].split(':')[0]).resolve()
    executable = args.sonic_root/'gear_sonic_deploy/target/release/g1_deploy_onnx_ref'

    def linked(env):
        result = subprocess.run(['ldd', str(executable)], env=env, capture_output=True, text=True, check=True)
        paths = {}
        for line in result.stdout.splitlines():
            parts = line.split()
            if len(parts) > 2 and parts[0] in ('libddsc.so.0', 'libddscxx.so.0'):
                paths[parts[0]] = parts[2]
        return paths

    old_paths, fixed_paths = linked(inherited), linked(fixed)
    assert len(fixed_paths) == 2
    for path in fixed_paths.values():
        assert Path(path).resolve().parent == directory, fixed_paths
    # Actually dlopen the C++ library and inspect its transitive C dependency;
    # this checks runtime loading rather than relying only on string ordering.
    code = '''import ctypes,json
ctypes.CDLL("libddscxx.so.0")
ctypes.CDLL("libddsc.so.0")
paths=sorted({line.split()[-1] for line in open("/proc/self/maps")
              if "/libddsc" in line})
print(json.dumps(paths))
'''
    result = subprocess.run([sys.executable, '-c', code], env=fixed, capture_output=True, text=True, check=True)
    loaded = json.loads(result.stdout)
    assert len(loaded) == 2 and all(Path(path).resolve().parent == directory for path in loaded), loaded
    report = {'status': 'passed', 'before': old_paths, 'after': fixed_paths,
              'actually_loaded_libraries': loaded, 'parent_environment_unchanged': True,
              'inherited_dds_interface_overrides_cleared': True,
              'live_sonic_dds_gpu_tested': False}
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
