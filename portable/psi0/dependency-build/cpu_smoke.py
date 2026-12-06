"""Minimal imports only; not full LeRobot dependencies, GPU or input-device acceptance."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

if not sys.flags.isolated or not sys.dont_write_bytecode:
    raise RuntimeError('Use -I -B')
rows = json.loads(Path('/recipe/derived-wheels.json').read_text())
for row in rows:
    p = Path('/wheels') / row['file']
    if p.stat().st_size != row['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
        raise ValueError('Unexpected derived wheel')
subprocess.run([sys.executable, '-I', '-B', '-m', 'venv', '/tmp/runtime-env'], check=True)
python = '/tmp/runtime-env/bin/python'
Path('/tmp/runtime.lock').write_text(''.join('/wheels/' + r['file'] + ' --hash=sha256:' + r['sha256'] + '\n' for r in rows))
subprocess.run([python, '-I', '-B', '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile',
                '--require-hashes', '-r', '/tmp/runtime.lock'], check=True)
code = '''
import antlr4, evdev, lerobot, importlib.metadata, json
from pathlib import Path
for module in [antlr4, evdev, lerobot]:
    assert Path(module.__file__).resolve().is_relative_to(Path('/tmp/runtime-env'))
stream = antlr4.InputStream('dojo')
assert stream.LA(1) == ord('d')
stream.consume()
assert stream.index == 1
event = evdev.InputEvent(1, 2, evdev.ecodes.EV_KEY, evdev.ecodes.KEY_A, 1)
assert evdev.categorize(event).keycode == 'KEY_A'
assert lerobot.__version__ == '0.3.3'
versions = {name:importlib.metadata.version(name) for name in ['antlr4-python3-runtime','evdev','lerobot']}
assert versions == {'antlr4-python3-runtime':'4.9.3','evdev':'1.6.1','lerobot':'0.3.3'}
print(json.dumps({'status':'passed','scope':'minimal CPU imports, ANTLR stream and synthetic evdev event; no hardware, GPU or LeRobot training', 'versions':versions}))
'''
result = subprocess.check_output([python, '-I', '-B', '-c', code], text=True)
Path('/output/smoke.json').write_text(result)
print(result)
