"""Download fixed scene archives into an explicit external workspace and verify SHA256."""
import argparse,hashlib,json,os,sys,urllib.request,urllib.parse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
class SafeRedirect(urllib.request.HTTPRedirectHandler):
 def redirect_request(self, req, fp, code, msg, headers, newurl):
  follow=super().redirect_request(req, fp, code, msg, headers, newurl)
  if follow is not None and urllib.parse.urlsplit(req.full_url)[:2]!=urllib.parse.urlsplit(newurl)[:2]:
   follow.remove_header('Authorization')
  return follow

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['list','download','verify']);p.add_argument('--bundle');p.add_argument('--output',type=Path);p.add_argument('--token-file',type=Path);a=p.parse_args()
 catalog=json.loads((ROOT/'resources/scene-downloads.json').read_text())
 if a.action=='list':print(json.dumps(catalog,indent=2,ensure_ascii=False));return
 rows=[r for r in catalog['resources'] if r['id']==a.bundle]
 if len(rows)!=1 or a.output is None:p.error('Explicit --bundle and --output required')
 r=rows[0]
 if a.action=='download' and r.get('download_enabled') is False:
  p.error(r.get('download_block_reason','This bundle is withheld from distribution; see asset acquisition instructions.'))
 out=a.output.resolve()
 if not a.output.is_absolute() or out.is_relative_to(ROOT):p.error('Use an absolute output path outside the checkout')
 out.mkdir(parents=True,exist_ok=True);target=out/Path(r['url']).name
 if a.action=='download':
  if target.exists():p.error('Target exists; use verify or a new workspace')
  headers={}
  if a.token_file:
   token=a.token_file.read_text().strip()
   if not token or any(c.isspace() for c in token):p.error('Invalid token file')
   headers['Authorization']='Bearer '+token
  req=urllib.request.Request(r['url'],headers=headers);temp=target.with_name(target.name+'.partial')
  h=hashlib.sha256();size=0
  try:
   with urllib.request.build_opener(SafeRedirect()).open(req,timeout=120) as response,temp.open('xb') as f:
    while block:=response.read(8<<20):
     f.write(block);h.update(block);size+=len(block)
     if size>r['bytes']:raise ValueError('Download exceeds frozen size')
   if size!=r['bytes'] or h.hexdigest()!=r['sha256']:raise ValueError('Download size or SHA256 differs')
   temp.rename(target)
  except BaseException:
   # Only remove the partial file created by this call.
   if 'f' in locals() and temp.exists():temp.unlink()
   raise
 else:
  h=hashlib.sha256();size=0
  with target.open('rb') as f:
   while block:=f.read(8<<20):h.update(block);size+=len(block)
  if size!=r['bytes'] or h.hexdigest()!=r['sha256']:raise ValueError('File identity differs')
 receipt=dict(status='passed',resource_id=r['id'],revision=r.get('revision',catalog['revision']),bytes=size,sha256=h.hexdigest(),operation=a.action,full_payload_verified=True,extracted=False)
 (out/(r['id']+'-'+a.action+'.json')).write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt))
if __name__=='__main__':
 try:main()
 except Exception as e:
  # Do not emit request headers or credentials.
  print('ERROR: '+type(e).__name__+': '+str(e),file=sys.stderr);sys.exit(1)
