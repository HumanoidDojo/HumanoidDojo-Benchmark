"""Reproducible MuJoCo visual-only lighting revision with original backups."""
from pathlib import Path
import json, shutil, xml.etree.ElementTree as E
ROOT=Path(__file__).resolve().parents[1]
backup=ROOT/'artifacts/lighting_before';backup.mkdir(exist_ok=True)
for p in (ROOT/'scenes').glob('*/scene*.xml'):
 if p.name not in ('scene.xml','scene_g1.xml'):continue
 dst=backup/p.parent.name/p.name;dst.parent.mkdir(exist_ok=True)
 if not dst.exists():shutil.copy2(p,dst)
 t=E.parse(p);r=t.getroot();v=r.find('visual')
 def settings(tag,**attrs):
  node=v.find(tag)
  if node is None:node=E.SubElement(v,tag)
  node.attrib.update(attrs)
 settings('headlight',ambient='.16 .17 .19',diffuse='.20 .20 .20',specular='.08 .08 .08')
 settings('quality',shadowsize='4096',offsamples='4')
 settings('map',shadowclip='1.5',shadowscale='.8')
 asset=r.find('asset')
 # A neutral backdrop keeps the eye adapted to the scene instead of a black void.
 for node in list(asset):
  if node.tag=='texture' and node.get('type')=='skybox':asset.remove(node)
 E.SubElement(asset,'texture',name='hb_studio_sky',type='skybox',builtin='gradient',rgb1='.25 .29 .34',rgb2='.62 .65 .69',width='512',height='3072')
 for parent in r.iter():
  for child in list(parent):
   if child.tag=='light':parent.remove(child)
 folder=p.parent
 size=(json.loads((folder/'scene_spec.json').read_text())['room']['size'] if (folder/'scene_spec.json').exists() else json.loads((folder/'layout.json').read_text())['room_m'])
 x,y=size[:2];wb=r.find('worldbody')
 for name,pos,direction,diffuse,shadow in [
  ('key',(x*.15,y*.2,9),'.35 .45 -1','.64 .60 .54','true'),
  ('fill',(x*.9,y*.7,7),'-.5 -.25 -1','.22 .26 .32','false'),
  ('rim',(x*.4,y,8),'.1 -.6 -1','.16 .17 .19','false')]:
  E.SubElement(wb,'light',name='hb_'+name,pos=' '.join(map(str,pos)),dir=direction,directional='true',diffuse=diffuse,ambient='0 0 0',specular='.12 .12 .12' if name=='key' else '0 0 0',castshadow=shadow)
 E.indent(t,space='  ');t.write(p,encoding='utf-8',xml_declaration=True)
for p in (ROOT/'artifacts/mujoco').glob('*.png'):
 if not (backup/p.name).exists():shutil.copy2(p,backup/p.name)
print('Lighting updated; originals in',backup)
