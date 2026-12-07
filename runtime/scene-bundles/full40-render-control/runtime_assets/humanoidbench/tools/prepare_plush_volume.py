"""Build a connected tetrahedral cage from Blender-authored plush surfaces."""
import json,itertools
from pathlib import Path
import numpy as np
from scipy.spatial import Delaunay,cKDTree
R=Path(__file__).resolve().parents[1];folder=R/'asset_library/deformable_plush';src=json.loads((folder/'surface.json').read_text());ell=[];boxes=[]
for part in src['parts']:
 v=np.asarray(part['vertices']);lo,hi=v.min(0),v.max(0);size=hi-lo
 if 'sole' in part['name'].lower():boxes.append(((lo+hi)/2,size/2));continue
 if min(size)<.018 or max(size)<.035:continue
 ell.append(((lo+hi)/2,size/2))
def inside(p,factor=1.08):
 p=np.asarray(p);return np.min([np.sum(((p-c)/(r*factor))**2,axis=-1) for c,r in ell]+[np.max(abs((p-c)/(r*factor)),axis=-1) for c,r in boxes],axis=0)<=1
lo=np.min([c-r for c,r in ell],0);hi=np.max([c+r for c,r in ell],0)
grid=np.array(list(itertools.product(*[np.arange(a,b+.001,.05) for a,b in zip(lo,hi)])));pts=list(grid[inside(grid,1)])
for c,r in ell:
 pts.append(c)
 for d in itertools.product([-1,0,1],repeat=3):
  d=np.asarray(d,float)
  if np.sum(np.abs(d)) in [1]:pts.append(c+r*d/np.linalg.norm(d))
for c,r in boxes:
 for d in itertools.product([-1,1],repeat=3):pts.append(c+r*np.array(d))
pts=np.unique(np.round(pts,6),axis=0);tet=Delaunay(pts,qhull_options='QJ').simplices
vol=np.linalg.det(pts[tet[:,1:]]-pts[tet[:,0,None]])/6;length=np.max(np.linalg.norm(pts[tet][:,:,None]-pts[tet][:,None,:],axis=-1),axis=(1,2))
keep=inside(pts[tet].mean(1))&(abs(vol)>1e-10)&(length<.11);tet=tet[keep];vol=vol[keep];tet[vol<0]=tet[vol<0][:,[1,0,2,3]]
# Keep only the largest face/vertex-connected component.
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
edges=np.concatenate([tet[:,[i,j]] for i in range(4) for j in range(i)]);graph=coo_matrix((np.ones(len(edges)),(edges[:,0],edges[:,1])),shape=(len(pts),len(pts)));_,lab=connected_components(graph,directed=False);best=np.bincount(lab[np.unique(tet)]).argmax();tet=tet[lab[tet[:,0]]==best]
used=np.unique(tet);remap=np.full(len(pts),-1);remap[used]=np.arange(len(used));pts=pts[used];tet=remap[tet]
# Tiny central carrier anchors keep task pose/editing meaningful without a rigid shell.
center=np.array([0,0,.085]);pins=np.argsort(np.linalg.norm(pts-center,axis=1))[:3].tolist()
tree=cKDTree(pts)
for part in src['parts']:
 d,idx=tree.query(part['vertices'],k=4);w=1/np.maximum(d,.005)**2;w/=w.sum(1)[:,None];part['nodes']=idx.tolist();part['weights']=w.tolist()
src.update(points=pts.tolist(),tetrahedra=tet.tolist(),pins=pins,young=1000.,poisson=.12,damping=.0003,radius=.0015,joint_damping=1.,timestep=.002)
(folder/'volume.json').write_text(json.dumps(src));print('nodes',len(pts),'tetrahedra',len(tet),'pins',pins)
