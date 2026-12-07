"""Restore baked Blender shader color/normal, source UV scale, and source light layout."""
import json,sys,math,shutil
from pathlib import Path
from pxr import Usd,UsdShade,UsdGeom,UsdLux,Sdf,Gf,Tf
R=Path(__file__).resolve().parents[1];key=sys.argv[1];folder=R/'isaac_assets'/key
meta=json.loads((R/'isaac_assets/source_looks.json').read_text())[key]
cal=meta.get('render_calibration',{}).get('isaac',{})
baked=json.loads((R/'textures_baked'/key/'manifest.json').read_text())['materials']
s=Usd.Stage.Open(str(folder/'native.usdc'));fixed=[]
for prim in list(s.Traverse()):
 if not prim.IsA(UsdShade.Material):continue
 name=prim.GetName();source=next((n for n in meta['materials'] if Tf.MakeValidIdentifier(n)==name),None)
 if source is None:continue
 m=meta['materials'][source];b=baked.get(source,{})
 shader=next((UsdShade.Shader(p) for p in prim.GetChildren() if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get()=='UsdPreviewSurface'),None)
 if not shader:continue
 root=str(prim.GetPath())
 uv=UsdShade.Shader.Define(s,root+'/RestoredUV');uv.CreateIdAttr('UsdPrimvarReader_float2');uv.CreateInput('varname',Sdf.ValueTypeNames.Token).Set('st');uv.CreateOutput('result',Sdf.ValueTypeNames.Float2)
 transform=UsdShade.Shader.Define(s,root+'/RestoredUVScale');transform.CreateIdAttr('UsdTransform2d');transform.CreateInput('in',Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(),'result')
 scale=m['uv_scales'][0][:2] if m['uv_scales'] else [1,1];transform.CreateInput('scale',Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*scale));transform.CreateOutput('result',Sdf.ValueTypeNames.Float2)
 def texture(name,path,normal=False):
  t=UsdShade.Shader.Define(s,root+'/'+name);t.CreateIdAttr('UsdUVTexture');t.CreateInput('file',Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(R/path)));t.CreateInput('sourceColorSpace',Sdf.ValueTypeNames.Token).Set('raw' if normal else 'sRGB');t.CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(transform.ConnectableAPI(),'result');t.CreateInput('wrapS',Sdf.ValueTypeNames.Token).Set('repeat');t.CreateInput('wrapT',Sdf.ValueTypeNames.Token).Set('repeat')
  if normal:t.CreateInput('scale',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2,2,2,1));t.CreateInput('bias',Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1,-1,-1,0))
  t.CreateOutput('rgb',Sdf.ValueTypeNames.Float3);return t
 if b.get('albedo'):
  t=texture('RestoredBlenderColor',b['albedo']);shader.CreateInput('diffuseColor',Sdf.ValueTypeNames.Color3f).ConnectToSource(t.ConnectableAPI(),'rgb')
  if b.get('normal'):
   t=texture('RestoredBlenderNormal',b['normal'],True);shader.CreateInput('normal',Sdf.ValueTypeNames.Normal3f).ConnectToSource(t.ConnectableAPI(),'rgb')
  fixed.append(source)
 # Existing direct roughness maps are retained; restore missing scalar parameters.
 for src,dst in [('Roughness','roughness'),('Metallic','metallic'),('Coat Weight','clearcoat'),('Coat Roughness','clearcoatRoughness')]:
  if not m[src]['links']:
   attr=shader.CreateInput(dst,Sdf.ValueTypeNames.Float);attr.DisconnectSource();attr.Set(float(m[src]['value']))
 # Direct exported maps also need the original UV scale.
 for p in prim.GetChildren():
  if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetIdAttr().Get()=='UsdUVTexture':UsdShade.Shader(p).CreateInput('st',Sdf.ValueTypeNames.Float2).ConnectToSource(transform.ConnectableAPI(),'result')
# RTX uses one active dome; remove the Blender USD world dome before recreating it.
if cal:
 for prim in list(s.Traverse()):
  if prim.IsA(UsdLux.DomeLight):s.RemovePrim(prim.GetPath())
# Recreate actual source positions, orientations, area sizes and color temperatures.
if s.GetPrimAtPath('/World/Lights'):s.RemovePrim('/World/Lights')
for i,light in enumerate(meta['lights']):
 path='/World/Lights/'+Tf.MakeValidIdentifier(light['name'])
 if light['type']=='SUN':
  obj=UsdLux.DistantLight.Define(s,path);obj.CreateAngleAttr(math.degrees(light['angle']));power=light['energy']*cal.get('sun_conversion',650)
 elif light['type']=='AREA':
  size=light['size']
  if light['shape']=='DISK':obj=UsdLux.DiskLight.Define(s,path);obj.CreateRadiusAttr(size/2);area=math.pi*(size/2)**2
  else:
   obj=UsdLux.RectLight.Define(s,path);height=light['size_y'] if light['shape']=='RECTANGLE' else size;obj.CreateWidthAttr(size);obj.CreateHeightAttr(height);area=size*height
  power=light['energy']*cal.get('area_conversion',350)/(math.pi*max(area,.01))
 else:continue
 obj.CreateIntensityAttr(power);obj.CreateColorAttr(Gf.Vec3f(*light['color']));UsdGeom.Xformable(obj).AddTransformOp().Set(Gf.Matrix4d(*sum(light['matrix'],[])).GetTranspose())
dome=UsdLux.DomeLight.Define(s,'/World/Lights/Environment');dome.CreateIntensityAttr(550);dome.CreateColorAttr(Gf.Vec3f(1,1,1))
if cal:
 w=meta.get('world',{});dome.CreateIntensityAttr(w.get('strength',.45)*cal.get('environment_conversion',1800))
 if w.get('texture') and Path(w['texture']).exists():dome.CreateTextureFileAttr(Sdf.AssetPath(w['texture']));dome.CreateTextureFormatAttr('latlong')
 else:dome.CreateColorAttr(Gf.Vec3f(*w.get('color',[1,1,1])))

camera=meta.get('camera')
if camera:
 path='/World/SourceCamera'
 if s.GetPrimAtPath(path):s.RemovePrim(path)
 c=UsdGeom.Camera.Define(s,path);aspect=camera['aspect']
 c.CreateProjectionAttr('orthographic' if camera['type']=='ORTHO' else 'perspective')
 aperture=camera['ortho_scale']*10 if camera['type']=='ORTHO' else camera['sensor_width']
 c.CreateHorizontalApertureAttr(aperture);c.CreateVerticalApertureAttr(aperture/aspect);c.CreateFocalLengthAttr(camera['lens']);c.CreateClippingRangeAttr(Gf.Vec2f(.05,200))
 c.AddTransformOp().Set(Gf.Matrix4d(*sum(camera['matrix'],[])).GetTranspose())
s.GetRootLayer().Save()
(folder/'look_restoration.json').write_text(json.dumps({'materials_restored':fixed,'source_lights':len(meta['lights']),'source_view':meta['view'],'render_calibration':cal,'source_world':meta.get('world',{}),'note':'Source node baked albedo and tangent normal; source light layout. Radiometric light conversion calibrated for RTX; not identical render engines.'},indent=2))
print(key,'restored',len(fixed),'materials',len(meta['lights']),'lights')
