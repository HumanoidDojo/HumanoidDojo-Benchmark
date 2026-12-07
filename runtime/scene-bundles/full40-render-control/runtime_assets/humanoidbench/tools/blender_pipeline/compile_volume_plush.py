"""Compile saved Blender volume authoring into MuJoCo after the rigid USD export."""
import sys,json,xml.etree.ElementTree as ET
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path.insert(0,str(R));from humanoidbench.plush_volume import add_volume
scene=sys.argv[1];folder=R/'scenes'/scene;p=folder/'deformable.json'
if not p.exists():raise SystemExit(0)
spec=json.loads(p.read_text());root=ET.parse(folder/'scene.xml').getroot();add_volume(root,spec);root.find('option').set('timestep',str(spec.get('timestep',.00025)));ET.indent(root);ET.ElementTree(root).write(folder/'scene.xml',encoding='utf-8',xml_declaration=True)
print('Compiled volume plush:',len(spec['points']),'nodes')
