"""Read-only dense native archive reader. No simulation or source-side compilation."""
import ctypes,hashlib,json,os,struct
from pathlib import Path
import mujoco
import numpy as np
import zstandard
ROOT=Path(__file__).resolve().parents[1]
HEADER=struct.Struct('<BBHQQQQ')
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def checked_file(root,entry):
 p=(root/entry['path']).resolve(strict=True)
 if not p.is_relative_to(root.resolve()):raise ValueError('Archive path escapes input')
 if p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:raise ValueError('Archive file checksum mismatch')
 return p
class NativeSnapshot:
 def __init__(self):
  if mujoco.__version__!='3.3.1':raise ValueError('MuJoCo ABI must be 3.3.1')
  # Load pinned wheel library globally before the relocatable adapter.
  self.mj=ctypes.CDLL(str(next(Path(mujoco.__file__).parent.glob('libmujoco.so*'))),mode=ctypes.RTLD_GLOBAL)
  selected=os.environ.get('HUMANOIDDOJO_SCORING_NATIVE')
  library=Path(selected).expanduser().absolute() if selected else ROOT/'native/libphysics_snapshot.so'
  if not library.is_file():
   raise ValueError('Build the pinned snapshot reader with extensions/scoring/build_native.py and pass --native-library')
  if selected:
   receipt=library.with_suffix('.build.json')
   if not receipt.is_file():raise ValueError('Explicit native scoring library requires its .build.json receipt')
   identity=json.loads(receipt.read_text())
   if identity.get('mujoco_version')!='3.3.1' or identity.get('source_sha256')!=sha(ROOT/'native/physics_snapshot.cc') or identity.get('binary_sha256')!=sha(library):
    raise ValueError('Native scoring library/source/ABI identity mismatch')
  self.lib=ctypes.CDLL(str(library))
  self.lib.gb_snapshot_error.restype=ctypes.c_char_p
  self.lib.gb_snapshot_restore.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
  self.lib.gb_snapshot_pack.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t]
  self.lib.gb_snapshot_size.argtypes=[ctypes.c_void_p,ctypes.c_void_p];self.lib.gb_snapshot_size.restype=ctypes.c_size_t
 def restore(self,model,data,value):
  b=ctypes.create_string_buffer(value)
  if self.lib.gb_snapshot_restore(model._address,data._address,b,len(value)):raise ValueError(self.lib.gb_snapshot_error().decode())
 def pack(self,model,data):
  n=self.lib.gb_snapshot_size(model._address,data._address)
  if not n:raise ValueError(self.lib.gb_snapshot_error().decode())
  b=ctypes.create_string_buffer(n)
  if self.lib.gb_snapshot_pack(model._address,data._address,b,n):raise ValueError(self.lib.gb_snapshot_error().decode())
  return b.raw

def frames(path,manifest):
 dec=zstandard.ZstdDecompressor();total=0
 for chunk in manifest['chunks']:
  file=checked_file(path,chunk);prev=None;count=0
  with file.open('rb') as f:
   if f.read(8)!=b'GBPHYS1\0':raise ValueError('Bad archive magic')
   while head:=f.read(HEADER.size):
    if len(head)!=HEADER.size:raise ValueError('Truncated header')
    kind,delta,phase,step,scored,size,packed=HEADER.unpack(head)
    if delta not in (0,1) or not 0<size<=1<<30 or not 0<packed<=1<<30:raise ValueError('Invalid frame size or delta')
    blob=f.read(packed)
    if len(blob)!=packed:raise ValueError('Truncated payload')
    raw=dec.decompress(blob,max_output_size=size)
    if len(raw)!=size:raise ValueError('Invalid decoded size')
    if delta:
     if prev is None or len(prev)!=size:raise ValueError('Invalid delta chain')
     raw=np.bitwise_xor(np.frombuffer(raw,np.uint8),np.frombuffer(prev,np.uint8)).tobytes()
    prev=raw;count+=1;total+=1
    yield dict(kind=kind,phase=phase,global_step=step,scored_step=scored,state=raw)
  if count!=chunk['frames']:raise ValueError('Chunk frame count mismatch')
 if total!=manifest['frames']:raise ValueError('Total frame count mismatch')

def restored_frames(path,m,model,data):
 native=NativeSnapshot();fields=[];offset=0
 for e in m['state_schema']:
  dtype=np.dtype(e['dtype'])
  if dtype.hasobject or e['bytes']!=int(np.prod(e['shape']))*dtype.itemsize:raise ValueError('Invalid state schema')
  end=offset+e['bytes']
  if e['name'].startswith('model.'):
   array=getattr(model,e['name'][6:])
   if list(array.shape)!=e['shape'] or array.dtype!=dtype:raise ValueError('Model state schema mismatch')
   fields.append((array,dtype,offset,end))
  offset=end
 for rec in frames(path,m):
  if rec['phase']!=m['phases']['scored'] or rec['kind']==m['kinds'].get('inference_state'):continue
  raw=rec.pop('state')
  for array,dtype,a,b in fields:array[:]=np.frombuffer(raw[a:b],dtype=dtype).reshape(array.shape)
  native.restore(model,data,raw[offset:])
  yield rec
