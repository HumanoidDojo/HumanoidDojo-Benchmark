"""Shared Isaac Sim 5.1 render profile; import after SimulationApp initialization.

For robot collection, call apply_profile(stage) AFTER creating sensor render products.
Changing a sample cap does not wait for an image to finish rendering.
"""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def load_profile(scene=None):
 path=ROOT/'scene_profiles'/(scene+'.json') if scene else ROOT/'render_profile.json'
 return json.loads(path.read_text())

def apply_profile(stage,viewport=None,profile=None):
 import carb
 from pxr import UsdGeom,UsdRender,Sdf,Gf
 profile=profile or json.loads(stage.GetRootLayer().customLayerData.get('fixedRenderProfile','null')) or load_profile()
 settings=carb.settings.get_settings()
 for path,value in profile['settings'].items():settings.set(path,value)
 settings.set('/app/viewport/grid/enabled',False)
 if viewport is not None:
  viewport.resolution=tuple(profile['resolution'])
  viewport.resolution_scale=profile['resolution_scale']
 products=[]
 for prim in stage.Traverse():
  if prim.IsA(UsdGeom.Camera):UsdGeom.Camera(prim).GetFStopAttr().Set(0.)
  if prim.IsA(UsdRender.Product):products.append(prim)
 if viewport is not None:
  prim=stage.GetPrimAtPath(str(viewport.render_product_path))
  if prim and all(p.GetPath()!=prim.GetPath() for p in products):products.append(prim)
 for prim in products:
  for name,value in profile['render_product_attributes'].items():
   attr=prim.GetAttribute(name)
   if not attr:attr=prim.CreateAttribute(name,Sdf.ValueTypeNames.Bool if isinstance(value,bool) else Sdf.ValueTypeNames.Float if isinstance(value,float) else Sdf.ValueTypeNames.Int)
   attr.Set(value)
  UsdRender.Product(prim).CreateResolutionAttr(Gf.Vec2i(*profile['resolution']))
  prim.CreateAttribute('omni:rtx:rendermode',Sdf.ValueTypeNames.Token).Set('PathTracing')
  prim.CreateAttribute('omni:rtx:post:dof:enabled',Sdf.ValueTypeNames.Bool).Set(False)
  prim.CreateAttribute('omni:rtx:pt:dlss:enabled',Sdf.ValueTypeNames.Bool).Set(False)
 return profile
