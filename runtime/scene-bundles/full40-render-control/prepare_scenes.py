"""Extract the frozen full40 archive into a new directory, verifying each file."""
import argparse,hashlib,json,subprocess,sys,tarfile
from pathlib import Path
B=Path(__file__).resolve().parent
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for c in iter(lambda:f.read(8<<20),b''):h.update(c)
 return h.hexdigest()
def main():
 if not sys.flags.isolated:raise ValueError('Use python3 -I -B prepare_scenes.py')
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',required=True,type=Path);a=p.parse_args();out=a.output.absolute()
 if out.exists() or out.is_symlink():raise ValueError('Output must be new')
 out=out.resolve()
 if out.is_relative_to(B) or B.is_relative_to(out) or any(x.startswith('Dataset.v') for x in out.parts):raise ValueError('Protected output path')
 archive=B/'resources/full40.tar.zst';meta=json.loads((B/'scene-archive.json').read_text());rows=json.loads((B/'resources/scene-files.json').read_text())['files'];expected={r['path']:r for r in rows}
 if archive.stat().st_size!=meta['bytes'] or sha(archive)!=meta['sha256']:raise ValueError('Archive checksum mismatch')
 seen=set();out.mkdir(parents=True)
 child=subprocess.Popen(['zstd','--decompress','--long=30','--stdout',str(archive)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 try:
  with tarfile.open(fileobj=child.stdout,mode='r|') as tar:
   for member in tar:
    name=Path(member.name)
    if name.is_absolute() or '..' in name.parts or name.parts[0]!='full40':raise ValueError('Invalid archive member')
    if member.isdir():continue
    rel=name.relative_to('full40').as_posix()
    if not member.isfile() or rel not in expected or rel in seen:raise ValueError('Unexpected member '+rel)
    row=expected[rel]
    if member.size!=row['bytes']:raise ValueError('Size mismatch '+rel)
    dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256()
    with tar.extractfile(member) as source,dst.open('xb') as target:
     while chunk:=source.read(8<<20):h.update(chunk);target.write(chunk)
    if h.hexdigest()!=row['sha256']:raise ValueError('Checksum mismatch '+rel)
    seen.add(rel)
  if child.wait()!=0:raise ValueError(child.stderr.read().decode())
  if seen!=set(expected):raise ValueError('Missing archive files')
  (out/'files.json').write_text(json.dumps(rows,indent=2));print(json.dumps(dict(status='passed',files=len(rows),tasks=40,initial_states=800,output=str(out))))
 finally:
  if child.poll() is None:child.terminate();child.wait()
if __name__=='__main__':main()
