"""Download pinned scene, upstream controllers and any published checkpoint; verify every file."""
import argparse,hashlib,json,urllib.request,urllib.parse
from pathlib import Path

class Redirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self,req,fp,code,msg,headers,url):
  nxt=super().redirect_request(req,fp,code,msg,headers,url)
  if nxt and urllib.parse.urlsplit(req.full_url)[:2]!=urllib.parse.urlsplit(url)[:2]:nxt.remove_header('Authorization')
  return nxt

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--token-file',type=Path);a=p.parse_args()
 spec=json.loads(Path(__file__).with_name('release.json').read_text())
 if not spec['revision']:raise ValueError('Release has not been uploaded and pinned')
 output=a.output.resolve();output.mkdir(parents=True,exist_ok=True);headers={}
 if a.token_file:headers['Authorization']='Bearer '+a.token_file.read_text().strip()
 rows=[(spec['scene'],output/spec['scene']['filename'])]+[(r,output/'controllers'/r['filename']) for r in spec['controllers']]
 if spec['checkpoint'].get('distribution')=='included_private_hub':rows += [(r,output/'checkpoint'/r['path']) for r in spec['checkpoint']['files']]
 else:print('Formal checkpoint is user-provided; see release.json for its exact identity.',flush=True)
 for row,target in rows:
  target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():
   h=hashlib.sha256()
   with target.open('rb') as f:
    for b in iter(lambda:f.read(8<<20),b''):h.update(b)
   if target.stat().st_size==row['bytes'] and h.hexdigest()==row['sha256']:continue
   raise ValueError('Existing file differs: '+str(target))
  url=row.get('url') or ('https://huggingface.co/datasets/'+spec['repository']+'/resolve/'+spec['revision']+'/'+urllib.parse.quote(row['hub_path'],safe='/'))
  partial=target.with_name(target.name+'.partial');h=hashlib.sha256();size=0;created=False
  try:
   with urllib.request.build_opener(Redirect()).open(urllib.request.Request(url,headers=headers),timeout=180) as src,partial.open('xb') as dst:
    created=True
    while b:=src.read(8<<20):
     size+=len(b)
     if size>row['bytes']:raise ValueError('Download exceeds manifest size')
     dst.write(b);h.update(b)
   if size!=row['bytes'] or h.hexdigest()!=row['sha256']:raise ValueError('Download identity mismatch')
   partial.rename(target)
  except BaseException:
   if created and partial.exists():partial.unlink()
   raise
  print('Verified '+str(target),flush=True)
 (output/'DOWNLOAD.json').write_text(json.dumps({'release':spec['id'],'revision':spec['revision'],'files_verified':len(rows)},indent=2))
if __name__=='__main__':main()
