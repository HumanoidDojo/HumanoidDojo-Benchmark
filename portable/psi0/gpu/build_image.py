"""Verify a frozen wheelhouse and build an offline, content-addressed GPU environment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--bundle',required=True,type=Path,help='Folder containing wheels/, requirements.lock and wheels-manifest.json')
parser.add_argument('--receipt',required=True,type=Path,help='New JSON output outside the bundle')
args = parser.parse_args()
bundle = args.bundle.resolve(strict=True)
receipt = args.receipt.resolve()
if receipt.exists() or receipt.is_relative_to(bundle):
    parser.error('receipt must be a new path outside the build bundle')
if any(p.name.startswith('Dataset.v') for p in [receipt,*receipt.parents]):
    parser.error('Build receipts must stay outside the original dataset tree')
records = json.loads((bundle/'wheels-manifest.json').read_text())
expected = set()
for row in records:
    name = row['file']
    if Path(name).name != name:
        raise ValueError('Wheel path must be a filename')
    path = bundle/'wheels'/name
    if path.is_symlink() or path.stat().st_size != row['bytes']:
        raise ValueError('Wheel file differs: '+name)
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    if h.hexdigest() != row['sha256']:
        raise ValueError('Wheel checksum differs: '+name)
    expected.add(name)
if expected != {p.name for p in (bundle/'wheels').iterdir()}:
    raise ValueError('Unlisted files in wheelhouse')
lock = ''.join(f"{r['name']}=={r['version']} --hash=sha256:{r['sha256']}\n" for r in records)
if (bundle/'requirements.lock').read_text() != lock:
    raise ValueError('Lock file differs from wheel manifest')
receipt.parent.mkdir(parents=True,exist_ok=True)
iid = receipt.with_suffix('.iid')
if iid.exists():
    raise FileExistsError(iid)
dockerfile = Path(__file__).with_name('Dockerfile')
subprocess.run(['docker','--context','default','build','--network','none','--pull=false',
                '--iidfile',str(iid),'-f',str(dockerfile),str(bundle)],check=True)
image = iid.read_text().strip()
metadata = json.loads(subprocess.check_output(['docker','--context','default','image','inspect',image],text=True))[0]
receipt.write_text(json.dumps(dict(status='built_not_yet_validated',image_id=image,
    image_bytes=metadata['Size'],base_image=Path(__file__).with_name('base-image.txt').read_text().strip(),
    requirements_sha256=hashlib.sha256(lock.encode()).hexdigest(),
    dockerfile_sha256=hashlib.sha256(dockerfile.read_bytes()).hexdigest(),
    wheel_count=len(records)),indent=2)+'\n')
print(image)
