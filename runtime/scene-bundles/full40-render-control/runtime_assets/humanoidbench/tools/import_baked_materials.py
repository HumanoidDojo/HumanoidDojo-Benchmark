"""Bind baked Blender materials without editing physics or interaction structure."""
from pathlib import Path
import json,shutil,xml.etree.ElementTree as E,hashlib
R=Path(__file__).resolve().parents[1]
backup=R/'artifacts/materials_before';backup.mkdir(exist_ok=True)
reports=[]
for manifest in sorted((R/'textures_baked').glob('*/manifest.json')):
 data=json.loads(manifest.read_text());key=data['scene']
 for file in ['scene.xml','scene_g1.xml']:
  p=R/'scenes'/key/file;dst=backup/key/file;dst.parent.mkdir(exist_ok=True)
  if not dst.exists():shutil.copy2(p,dst)
  t=E.parse(dst);r=t.getroot();asset=r.find('asset');changed=[]
  for m in asset.findall('material'):
   name=m.get('name');source=data['mapping'].get(name)
   entry=data['materials'].get(source,{})
   if 'texture' not in entry:continue
   texname='baked_'+hashlib.sha256(name.encode()).hexdigest()[:16]
   E.SubElement(asset,'texture',name=texname,type='2d',file='../../'+entry['texture'])
   old_rgba=m.get('rgba','1 1 1 1').split()
   m.set('texture',texname);m.set('texuniform','false')
   m.set('rgba',m.get('rgba') if name=='hb_floor_muted' else '1 1 1 '+old_rgba[3])
   rough=entry['roughness'];metal=entry['metallic']
   # MuJoCo's specular/shininess approximate, not implement, metallic-roughness PBR.
   m.set('specular',str(round(.08+(1-rough)*(.25+.25*metal),4)))
   m.set('shininess',str(round(max(.02,(1-rough)**2),4)))
   changed.append(name)
  E.indent(t,space='  ');t.write(p,encoding='utf-8',xml_declaration=True)
  reports.append({'scene':key,'file':file,'baked_materials':len(changed),'names':changed})
 for image in (R/'artifacts/mujoco').glob(key+'*.png'):
  if not (backup/image.name).exists():shutil.copy2(image,backup/image.name)
(R/'artifacts/material_import_report.json').write_text(json.dumps(reports,indent=2))
print([(x['scene'],x['file'],x['baked_materials']) for x in reports])
