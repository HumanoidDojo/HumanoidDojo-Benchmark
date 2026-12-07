"""Convert the saved manufacturer 3DS to mesh data for Blender authoring.
Requires pyassimp and libassimp; source URL/hash are recorded in source.json.
Assimp's root conversion to Y-up is intentionally omitted: the CAD vertices
are already metric Z-up. Appearance is authored in import_wilkhahn_at.py.
"""
from pathlib import Path
import json,hashlib,pyassimp,numpy as np
R=Path(__file__).resolve().parents[2];folder=R/'source/external/wilkhahn_at';meta=json.loads((folder/'source.json').read_text())
assert hashlib.sha256((folder/'original.zip').read_bytes()).hexdigest()==meta['sha256']
source=next(folder.rglob(meta['selected']));rows=[]
with pyassimp.load(str(source)) as scene:
 # Common assembly origin, never normalize individual parts independently.
 allv=np.concatenate([m.vertices for m in scene.meshes]);origin_x=round(float((allv[:,0].min()+allv[:,0].max())/2))
 for i,m in enumerate(scene.meshes):
  vertices=m.vertices.copy();vertices[:,0]-=origin_x
  rows.append({'id':i,'vertices':vertices.tolist(),'faces':m.faces.tolist()})
(folder/'meshes.json').write_text(json.dumps(rows))
print(len(rows),'manufacturer mesh components')
