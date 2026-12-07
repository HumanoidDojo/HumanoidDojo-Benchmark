"""Shared soft-body bounds, contact ownership and CPU skinning for both renderers."""
import numpy as np
import mujoco
PREFIX='H_doll_floor_volume'
def flex_id(m,name):
 return mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_FLEX,PREFIX) if name=='H_doll_floor' else -1
def contact_names(m,c):
 names=[]
 for side,g in enumerate((c.geom1,c.geom2)):
  if g>=0:names.append(m.body(m.geom_bodyid[g]).name)
  else:
   f=int(c.flex[side]);names.append('H_doll_floor' if f>=0 and mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_FLEX,f)==PREFIX else 'deformable')
 return names
class Skinner:
 def __init__(self,m,skin):
  self.m=m;self.skin=skin;self.n=int(m.skin_vertnum[skin]);a=m.skin_vertadr[skin];verts=m.skin_vert[a:a+self.n];ids=[];bs=[];ws=[];locals=[]
  for bone in range(m.skin_boneadr[skin],m.skin_boneadr[skin]+m.skin_bonenum[skin]):
   start=m.skin_bonevertadr[bone];n=m.skin_bonevertnum[bone];idx=m.skin_bonevertid[start:start+n];rot=np.zeros(9);mujoco.mju_quat2Mat(rot,m.skin_bonebindquat[bone]);local=(verts[idx]-m.skin_bonebindpos[bone])@rot.reshape(3,3)
   ids.extend(idx);bs.extend([m.skin_bonebodyid[bone]]*n);ws.extend(m.skin_bonevertweight[start:start+n]);locals.extend(local)
  self.ids=np.array(ids,int);self.bodies=np.array(bs,int);self.weights=np.array(ws);self.local=np.array(locals)
 def vertices(self,d):
  points=np.einsum('nij,nj->ni',d.xmat[self.bodies].reshape(-1,3,3),self.local)+d.xpos[self.bodies]
  out=np.zeros((self.n,3));np.add.at(out,self.ids,points*self.weights[:,None]);return out

 def normals(self,points):
  m=self.m;a=m.skin_faceadr[self.skin];n=m.skin_facenum[self.skin];faces=m.skin_face[a:a+n]
  v=np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])
  out=np.zeros_like(points)
  for column in range(3):np.add.at(out,faces[:,column],v)
  return out/np.maximum(np.linalg.norm(out,axis=1)[:,None],1e-12)
