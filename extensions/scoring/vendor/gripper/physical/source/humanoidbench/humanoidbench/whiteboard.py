"""Contact-driven whiteboard ink removal; ink meshes originate in Blender."""
import numpy as np
import mujoco
class Whiteboard:
 def __init__(self,m):
  self.eraser=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'O14');self.board=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'O05')
  self.marks=[i for i in range(m.nbody) if m.body(i).name.startswith('WB_MARK_')];self.geoms=[np.where((m.geom_bodyid==i)&(m.geom_group!=2))[0] for i in self.marks];self.initial=[m.geom_rgba[g].copy() for g in self.geoms];self.erased=np.zeros(len(self.marks),bool)
 def reset(self,m):
  self.erased[:]=False
  for g,rgba in zip(self.geoms,self.initial):m.geom_rgba[g]=rgba
 def apply(self,m,d):
  if self.eraser<0 or self.board<0:return
  # Require physical contact with the board, not proximity alone.
  touching=any({int(m.geom_bodyid[c.geom1]),int(m.geom_bodyid[c.geom2])}=={self.eraser,self.board} for c in d.contact)
  if not touching:return
  center=d.xipos[self.eraser]
  for i,b in enumerate(self.marks):
   if not self.erased[i] and np.linalg.norm(d.xpos[b]-center)<.095:self.erased[i]=True;m.geom_rgba[self.geoms[i],3]=0
 def wipe_region(self,d):
  """World-space center and board-local extents of the authored ink."""
  if not self.marks:raise ValueError('No authored whiteboard ink')
  rot=d.xmat[self.board].reshape(3,3);points=(d.xpos[self.marks]-d.xpos[self.board])@rot
  lo=points.min(axis=0);hi=points.max(axis=0)
  return d.xpos[self.board]+rot@((lo+hi)/2),rot,(hi-lo)/2
 @property
 def coverage(self):return float(self.erased.mean()) if len(self.erased) else 0.
