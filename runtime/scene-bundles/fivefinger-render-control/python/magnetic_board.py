"""Optional short-range magnetic attraction for the office whiteboard eraser.

This is a force approximation (no equality constraint or teleport). Call before each
mj_step. The contact solver supplies tangential friction. Not a general magnetic field.
"""
import numpy as np
import mujoco

class MagneticBoard:
 def __init__(self,model):
  self.board=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'O05')
  self.eraser=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'O14')
  self.previous=np.zeros(3);self.max_force=4.0;self.range_m=.03
 def apply(self,m,d):
  if self.board<0 or self.eraser<0:return
  d.xfrc_applied[self.eraser,:3]-=self.previous;self.previous[:]=0
  rot=d.xmat[self.board].reshape(3,3);normal=rot@np.array([0,-1,0]);offset=max((float((d.geom_xpos[g]-d.xpos[self.board])@normal)+float(np.abs(d.geom_xmat[g].reshape(3,3).T@normal)@m.geom_size[g]) for g in range(m.ngeom) if m.geom_bodyid[g]==self.board and m.geom_group[g]==2 and float(np.abs(d.geom_xmat[g].reshape(3,3).T@rot[:,2])@m.geom_size[g])>.2),default=.04);plane=d.xpos[self.board]+normal*offset
  loc=rot.T@(d.xipos[self.eraser]-d.xpos[self.board])
  if abs(loc[0])>.82 or not .05<loc[2]<.95:return
  gap=10.0
  for g in range(m.body_geomadr[self.eraser],m.body_geomadr[self.eraser]+m.body_geomnum[self.eraser]):
   if m.geom_group[g]!=2:continue
   support=float(np.abs(d.geom_xmat[g].reshape(3,3).T@normal)@m.geom_size[g])
   gap=min(gap,float((d.geom_xpos[g]-plane)@normal-support))
  if -.01<gap<self.range_m:
   self.previous=-normal*self.max_force*(1-max(0,gap)/self.range_m)**2
   d.xfrc_applied[self.eraser,:3]+=self.previous
