"""Check original Real CLI imports without starting a robot or collection session."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def check(prepared_root, python, sonic_source, output, runtime_check=False):
    root = Path(prepared_root).expanduser().resolve(strict=True)
    sonic = Path(sonic_source).expanduser().resolve(strict=True)
    interpreter = Path(python).expanduser().absolute()
    output = Path(output).expanduser().resolve()
    if output.exists() or root == output or root.is_relative_to(output) or output.is_relative_to(root):
        raise ValueError('Output must be new and separate from the prepared software')
    if not interpreter.is_file() or not (sonic/'psi_rtc_sonic_client.py').is_file():
        raise ValueError('Select an existing Conda Python and complete SONIC source')
    commands = [
        ('collection_launcher_help', root/'real/SONIC/launch_data_collection_dex1.py', ['--help'], '__main__'),
        ('collection_exporter_help', root/'real/SONIC/run_data_exporter_dex1.py', ['--help'], '__main__'),
        ('camera_driver_import', root/'real/SONIC/realsense_server.py', [], '__real_import_check__'),
    ]
    if runtime_check:
        commands.append(('deployment_client_check', root/'real/SONIC/run_psi0_rtc_sonic_dex1.py',
                         ['--official-client', str(sonic/'psi_rtc_sonic_client.py'),
                          '--instruction', 'software acceptance only', '--check'], '__main__'))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONNOUSERSITE='1', SONIC_DIR=str(sonic))
    for key in ('PYTHONPATH', 'PYTHONHOME', 'VIRTUAL_ENV', 'LD_PRELOAD'):
        env.pop(key, None)
    output.mkdir(parents=True)
    records = []
    for name, script, arguments, run_name in commands:
        # Explicit source imports under the selected interpreter. Do not borrow
        # another environment's site-packages or execute unsafe legacy deploy.py.
        bootstrap = ('import runpy,sys; sys.path[:0]='+repr([str(root), str(root/'src'), str(sonic)])+
                     '; sys.argv='+repr([str(script), *arguments])+
                     '; result=runpy.run_path('+repr(str(script))+',run_name='+repr(run_name)+')')
        if name == 'camera_driver_import':
            bootstrap += '; assert callable(result["start_server"]); assert len(result["FAKE_DEPTH_BYTES"]) == 614400; print("CAMERA MODULE READY; capture/server not started; original placeholder depth retained")'
        result = subprocess.run([str(interpreter), '-I', '-B', '-c', bootstrap],
                                cwd=output, env=env, capture_output=True, text=True, timeout=180)
        log = result.stdout+'\n'+result.stderr
        (output/(name+'.log')).write_text(log)
        records.append(dict(name=name, arguments=arguments, exit_code=result.returncode,
                            source_sha256=hashlib.sha256(script.read_bytes()).hexdigest(),
                            log_sha256=hashlib.sha256(log.encode()).hexdigest(), passed=result.returncode == 0))
    report = dict(schema='humanoiddojo-real-software-import-check-v1',
                  passed=all(row['passed'] for row in records), checks=records,
                  python=str(interpreter), prepared_root=str(root), sonic_source=str(sonic),
                  gpu_used=False, hardware_connected=False, collection_session_started=False,
                  scope='CLI import/argument startup, camera driver import and optional original client --check only; '
                        'not a loaded policy service, recorded camera stream or live controller check.')
    (output/'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared-root', type=Path, required=True)
    parser.add_argument('--python', type=Path, required=True)
    parser.add_argument('--sonic-source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--runtime-check', action='store_true', help='Also import original Unitree SDK client in its safe --check mode')
    args = parser.parse_args()
    try:
        report = check(args.prepared_root, args.python, args.sonic_source, args.output, args.runtime_check)
    except (ValueError, OSError, subprocess.SubprocessError) as error:
        parser.exit(2, str(error)+'\n')
    print(json.dumps(dict(passed=report['passed'], checks=len(report['checks']), hardware_connected=False)))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
