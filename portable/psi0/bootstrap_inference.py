"""Offline diagnostic dependency overlay; no training and no host environment."""
import hashlib
import importlib.metadata as metadata
import json
from pathlib import Path
import re
import subprocess
import sys

out = Path('/output')
assert sys.flags.isolated
expected = {
    'antlr4_python3_runtime-4.9.3-py3-none-any.whl': 'ab1a40b0432f14957dab8a694ca5f799e9d74112497202bcd53f6d0beafb13ac',
    'evdev-1.6.1-cp311-cp311-linux_x86_64.whl': '4f6c2b79d89ce00fcd04f231dd29496df9c1c10e455823493847c639a77d0b94',
    'lerobot-0.3.3-py3-none-any.whl': '0796dd7bdd5e7427186a28dc1cb0c798aa2a2fcf064d613e390fa1c0f65ffa6b',
}
for name, digest in expected.items():
    assert hashlib.sha256((Path('/wheels')/name).read_bytes()).hexdigest() == digest
subprocess.run([sys.executable, '-I', '-B', '-m', 'venv', '--system-site-packages', '/tmp/runtime-env'], check=True)
py = '/tmp/runtime-env/bin/python'
subprocess.run([py, '-I', '-B', '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-compile',
                '--ignore-installed', *['/wheels/'+n for n in expected]], check=True)
subprocess.run([py, '-I', '-B', '-m', 'pip', 'check'], check=True)
probe = '''import importlib.metadata as m,json,sys,re,torch,antlr4,evdev,lerobot
print(json.dumps(dict(python=sys.version,packages={re.sub(r'[-_.]+','-',d.metadata['Name'].lower()):d.version for d in m.distributions()},gpu=torch.cuda.get_device_name(0),overlay_imports={x.__name__:x.__file__ for x in [antlr4,evdev,lerobot]})))'''
report = json.loads(subprocess.check_output([py, '-I', '-B', '-c', probe], text=True))
lock = Path('/repo/portable/psi0/dependency-build/gpu-derived-requirements.lock').read_text()
pins = re.findall(r'^([A-Za-z0-9_.-]+)==([^\s\\]+)', lock, re.M)
for name, version in pins:
    assert report['packages'].get(name.lower().replace('_','-')) == version, (name, version, report['packages'].get(name.lower().replace('_','-')))
assert len(pins) == 138, len(pins)
assert all(p.startswith('/tmp/runtime-env/') for p in report['overlay_imports'].values())
report.update(status='passed', checked_lock_versions=len(pins), freshly_installed_wheels=expected,
              reused_base='explicit immutable isolated Docker image; 135 unchanged packages, not a fresh install of all 138',
              host_environment_reused=False)
(out/'environment.json').write_text(json.dumps(report, indent=2)+'\n')
subprocess.run([py, '-I', '-B', '/repo/portable/psi0/inference_check.py'], check=True)
