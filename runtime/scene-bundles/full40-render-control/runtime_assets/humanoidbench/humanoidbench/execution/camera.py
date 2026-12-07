"""Read-only camera planning against scene visual and collision geometry."""
import numpy as np,mujoco

def ignore_robot_for_rays(e):
 for g in range(e.model.ngeom):
  name=e.model.body(e.model.geom_bodyid[g]).name
  if name.startswith('g1_') or any(k in e.model.geom(g).name.lower() for k in ['ceiling','roof']):e.model.geom_group[g]=5

def clear(e,eye,target):
 delta=np.asarray(eye)-np.asarray(target);length=np.linalg.norm(delta)
 if length<.1:return False
 gid=np.array([-1],dtype=np.int32);distance=mujoco.mj_ray(e.model,e.data,np.asarray(target,float),delta/length,np.array([1,1,1,1,1,0],np.uint8),1,-1,gid)
 return distance<0 or distance>length+.03

def choose(e):
 """Frame current task geometry, rather than only the robot's spawn."""
 from .geometry import Geometry
 from .plans import program
 import itertools
 geometry=Geometry(e)
 # Use the authored floor footprint in the factory's recessed, L-shaped room.
 # A rectangular size alone also admits cameras outside the inset wall.
 floor_footprints=[]
 if e.scene=='factory':
  for gid in geometry.ids('Architecture'):
   a,b=geometry.geom_bounds(gid)
   if b[2]<=.02 and min((b-a)[:2])>1.:
    floor_footprints.append((a[:2],b[:2]))
 root=e.data.xpos[e.model.body('g1_pelvis').id].copy()
 rot=e.data.xmat[e.model.body('g1_pelvis').id].reshape(3,3)
 preferred=np.arctan2(rot[1,0],rot[0,0])-2.25
 primary=geometry.center(e.task['objects'][0])
 anchors=[(root+np.array([0,0,.15]),None,2.)]
 frame=[root+np.array([dx,dy,h]) for dx,dy,h in itertools.product([-.22,.22],[-.22,.22],[-.65,.55])]
 if np.linalg.norm(root[:2]-primary[:2])>3.5:
  anchors=[];frame=[]
 destinations={st['destination']:st.get('mode','surface') for st in program(e.scene,e.task['id'])['steps'] if st.get('destination')}
 for index,name in enumerate(e.task['objects']):
  lo,hi=geometry.bounds(name)
  center=(lo+hi)/2
  # Distant final destinations belong to the overview, not this operation close-up.
  if name in destinations and np.linalg.norm(center[:2]-primary[:2])>3.5:continue
  if name in destinations and np.max(hi-lo)>1.2:
   a,b=geometry.region(name,destinations[name]);center=(a+b)/2;center[2]=a[2]+.08
  extent=np.minimum((hi-lo)/2,[.55,.55,.6])
  frame.extend(center+np.array(v)*extent for v in itertools.product([-1,1],repeat=3))
  anchors.append((center,name,3. if index==0 else 1.5))
 points=np.asarray(frame);target=(points.min(0)+points.max(0))/2
 # A common 50 degree vertical FOV is applied by both renderers.
 tangent=np.tan(np.deg2rad(50/2))*.84
 candidates=[]
 for angle in preferred+np.linspace(-np.pi,np.pi,40,endpoint=False):
  for elevation in [25,35,45,55]:
   el=np.deg2rad(elevation);direction=np.array([np.cos(angle)*np.cos(el),np.sin(angle)*np.cos(el),np.sin(el)])
   right=np.cross([0,0,1],direction);right/=np.linalg.norm(right);up=np.cross(direction,right)
   offsets=points-target
   distance=max(1.65,float(np.max(offsets@direction+np.maximum(np.abs(offsets@up)/tangent,np.abs(offsets@right)/(tangent*4/3)))))
   eye=target+direction*distance
   if np.any(eye[:2]<.12) or np.any(eye[:2]>np.asarray(e.size[:2])-.12):continue
   if floor_footprints and not any(np.all(eye[:2]>=a+.08) and np.all(eye[:2]<=b-.08) for a,b in floor_footprints):continue
   if e.scene=='factory' and e.task['id']=='I06' and floor_footprints:
    # View the doorway from its approach corridor, not through the L return.
    corridor_edge=max(a[1] for a,b in floor_footprints)
    if eye[1]<corridor_edge+.25:continue
   score=0.
   for point,name,weight in anchors:
    ids=geometry.ids(name) if name else []
    groups=e.model.geom_group[ids].copy();e.model.geom_group[ids]=5
    visible=clear(e,eye,point)
    e.model.geom_group[ids]=groups
    score+=weight*float(visible)
    if name:
     lo,hi=geometry.bounds(name);axis=int(np.argmin((hi-lo)[:2]))
     if ((hi-lo)[axis]<.25 or (e.task['id']=='I05' and name=='F04')) and max((hi-lo)[:2])>1.:
      if (eye[axis]-point[axis])*(root[axis]-point[axis])<0:score-=3.
      score-=.8*(1-abs((eye-point)[axis])/max(np.linalg.norm((eye-point)[:2]),.01))
   score-=.035*distance+.06*abs((angle-preferred+np.pi)%(2*np.pi)-np.pi)+.002*elevation
   candidates.append((score,eye))
 if not candidates:raise RuntimeError('Task framing cannot fit inside room bounds')
 return max(candidates,key=lambda item:item[0])[1],target
