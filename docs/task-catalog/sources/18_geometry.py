import heapq
import numpy as np
import mujoco
class Geometry:
 def __init__(self,e):self.e=e;self.m=e.model;self.d=e.data;self.cache={}
 def ids(self,name):
  if name not in self.cache:
   b=self.m.body(name).id;desc={b}
   for i in range(b+1,self.m.nbody):
    if int(self.m.body_parentid[i]) in desc:desc.add(i)
   self.cache[name]=[g for g in range(self.m.ngeom) if int(self.m.geom_bodyid[g]) in desc and (self.m.geom_contype[g] or self.m.geom_conaffinity[g])]
  return self.cache[name]
 def geom_bounds(self,g):
  m,d=self.m,self.d;sz=m.geom_size[g];typ=m.geom_type[g];rot=d.geom_xmat[g].reshape(3,3)
  if typ==mujoco.mjtGeom.mjGEOM_SPHERE:ext=np.ones(3)*sz[0]
  elif typ==mujoco.mjtGeom.mjGEOM_ELLIPSOID:ext=np.sqrt(np.sum((rot*sz[None,:])**2,axis=1))
  elif typ==mujoco.mjtGeom.mjGEOM_MESH:
   mid=m.geom_dataid[g];start=m.mesh_vertadr[mid];count=m.mesh_vertnum[mid]
   points=m.mesh_vert[start:start+count]@rot.T+d.geom_xpos[g]
   return points.min(0),points.max(0)
  elif typ==mujoco.mjtGeom.mjGEOM_CYLINDER:ext=sz[0]*np.sqrt(np.sum(rot[:,:2]**2,axis=1))+sz[1]*np.abs(rot[:,2])
  elif typ==mujoco.mjtGeom.mjGEOM_CAPSULE:ext=sz[0]+sz[1]*np.abs(rot[:,2])
  else:ext=np.abs(rot)@sz
  return d.geom_xpos[g]-ext,d.geom_xpos[g]+ext
 def bounds(self,name):
  from humanoidbench.deformable import flex_id
  f=flex_id(self.m,name)
  if f>=0:
   a=self.m.flex_vertadr[f];n=self.m.flex_vertnum[f];v=self.d.flexvert_xpos[a:a+n];r=self.m.flex_radius[f];return v.min(0)-r,v.max(0)+r
  gs=self.ids(name)
  if not gs:raise ValueError('No collision geometry '+name)
  bounds=[self.geom_bounds(g) for g in gs];return np.min([x[0] for x in bounds],0),np.max([x[1] for x in bounds],0)
 def center(self,name):lo,hi=self.bounds(name);return (lo+hi)/2
 def grasp(self,name,handle=False):
  for item in self.e.catalog.get('openable',[])+self.e.catalog.get('movable',[]):
   if item.get('id')==name:
    site=item.get('handle_site',item.get('grasp_site'));i=mujoco.mj_name2id(self.m,mujoco.mjtObj.mjOBJ_SITE,site or '')
    if i>=0 and (handle or 'handle_site' in item):return self.d.site_xpos[i].copy()
  return self.center(name)
 def region(self,name,mode='surface'):
  authored=(self.e.task or {}).get('goals',{}).get('placement',{}).get(name)
  if authored and mode in ('surface','inside'):
   import itertools
   body=self.m.body(name).id;rot=self.d.xmat[body].reshape(3,3);pos=self.d.xpos[body]
   points=np.array([pos+rot@np.array(p) for p in itertools.product(*zip(authored['local_min'],authored['local_max']))])
   return points.min(0),points.max(0)
  lo,hi=self.bounds(name);surfaces=[]
  for g in self.ids(name):
   a,b=self.geom_bounds(g);size=b-a
   if size[2]<.18 and min(size[:2])>.16 :surfaces.append((a,b))
  if mode=='beside':
   p=lo.copy();p[:2]=(lo[:2]+hi[:2])/2;p[1]=lo[1]-.5;p[2]=0
   return p-np.array([.35,.35,0]),p+np.array([.35,.35,.6])
  if mode=='inside':
   # Interior XY bounded by walls; bottom is lowest horizontal plate, not cabinet base.
   basin=[g for g in self.ids(name) if 'basin' in self.m.geom(g).name]
   if basin:
    bb=[self.geom_bounds(g) for g in basin];lo=np.min([a for a,b in bb],0);hi=np.max([b for a,b in bb],0);eligible=[self.geom_bounds(g) for g in basin if 'bottom' in self.m.geom(g).name]
   else:eligible=surfaces
   floor=min((b[2] for a,b in eligible),default=lo[2]+.02)
   if eligible:
    a,b=min(eligible,key=lambda ab:ab[1][2]);lo=np.array([max(lo[0],a[0]),max(lo[1],a[1]),floor]);hi=np.array([min(hi[0],b[0]),min(hi[1],b[1]),hi[2]])
   lo=lo+np.array([.015,.015,0]);hi=hi-np.array([.015,.015,0]);return lo,hi
  if surfaces:
   a,b=max(surfaces,key=lambda ab:ab[1][2]) if mode=='upper' else min(surfaces,key=lambda ab:abs(ab[1][2]-.78))
   return np.array([a[0]+.02,a[1]+.02,b[2]]),np.array([b[0]-.02,b[1]-.02,b[2]+.6])
  return np.array([lo[0]+.02,lo[1]+.02,hi[2]]),np.array([hi[0]-.02,hi[1]-.02,hi[2]+.6])
 def grid(self,exclude=()):
  res=.15;shape=tuple((np.array(self.e.size[:2])/res).astype(int)+1);blocked=np.zeros(shape,bool);excluded=set(g for n in exclude for g in self.ids(n))
  for g in range(self.m.ngeom):
   if g in excluded or not self.m.geom_contype[g] or self.m.body(self.m.geom_bodyid[g]).name.startswith('g1_'):continue
   if self.m.geom_type[g]==mujoco.mjtGeom.mjGEOM_PLANE:continue
   lo,hi=self.geom_bounds(g)
   if hi[2]<.16 or lo[2]>1.55:continue
   a=np.maximum(0,np.floor((lo[:2]-.24)/res).astype(int));b=np.minimum(np.array(shape)-1,np.ceil((hi[:2]+.24)/res).astype(int))
   blocked[a[0]:b[0]+1,a[1]:b[1]+1]=True
  blocked[0,:]=True;blocked[-1,:]=True;blocked[:,0]=True;blocked[:,-1]=True
  return blocked,res
 def approach(self,name,start,handle=False):
  target=self.grasp(name,handle);grid,res=self.grid();candidates=[]
  for radius in [.5,.65,.8,.95]:
   for angle in np.linspace(-np.pi,np.pi,48,endpoint=False):
    p=target[:2]+radius*np.array([np.cos(angle),np.sin(angle)]);cell=np.round(p/res).astype(int)
    if np.all(cell>=0) and np.all(cell<grid.shape) and not grid[tuple(cell)]:candidates.append((radius+.1*np.linalg.norm(p-start[:2]),p))
  if not candidates:raise RuntimeError('no collision-free approach point: '+name)
  return min(candidates,key=lambda x:x[0])[1],target
 def route(self,start,goal):
  blocked,res=self.grid();src=tuple(np.clip(np.round(start[:2]/res).astype(int),0,np.array(blocked.shape)-1));dst=tuple(np.clip(np.round(goal[:2]/res).astype(int),0,np.array(blocked.shape)-1));blocked[src]=False
  queue=[(0,src)];parent={src:None};cost={src:0}
  while queue:
   _,p=heapq.heappop(queue)
   if p==dst:break
   for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
    q=(p[0]+dx,p[1]+dy)
    if not(0<=q[0]<blocked.shape[0] and 0<=q[1]<blocked.shape[1]) or blocked[q]:continue
    v=cost[p]+1
    if v<cost.get(q,1e9):cost[q]=v;parent[q]=p;heapq.heappush(queue,(v+abs(q[0]-dst[0])+abs(q[1]-dst[1]),q))
  if dst not in parent:raise RuntimeError('navigation path blocked')
  route=[];p=dst
  while p is not None:route.append(np.array(p)*res);p=parent[p]
  return route[::-1]+[np.asarray(goal[:2])]
