"""Compile Blender-authored tetrahedra and bind the visible surface to their nodes."""
import json,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
NAME='H_doll_floor_volume'
def add_volume(root,spec):
 body=root.find(".//body[@name='H_doll_floor']");assert body is not None
 # Retain body IDs for task/layout compatibility, but remove rigid collision shells.
 for b in body.iter('body'):
  for geom in b.findall('geom'):b.remove(geom)
  if b is not body:
   for joint in b.findall('joint'):b.remove(joint)
  inertial=b.find('inertial');inertial.set('mass','.00001');inertial.set('diaginertia','1e-8 1e-8 1e-8')
 body.find('inertial').set('mass','.001')
 body.find('inertial').set('diaginertia','1e-6 1e-6 1e-6')
 fmt=lambda x:' '.join(f'{float(v):.8g}' for v in np.asarray(x).ravel())
 pts=np.array(spec['points']);pins=spec['pins']
 if spec.get('joint_damping',0):
  defaults=root.find('default')
  if defaults is None:defaults=ET.SubElement(root,'default')
  soft=ET.SubElement(defaults,'default',{'class':NAME+'_internal'})
  ET.SubElement(soft,'joint',damping=str(spec['joint_damping']))
  body.set('childclass',NAME+'_internal')
 flex=ET.SubElement(body,'flexcomp',name=NAME,type='direct',dim='3',point=fmt(pts),element=' '.join(str(i) for t in spec['tetrahedra'] for i in t),mass=str(spec['mass']-.001),radius=str(spec['radius']),rgba='0 0 0 0',group='5')
 ET.SubElement(flex,'elasticity',young=str(spec['young']),poisson=str(spec['poisson']),damping=str(spec['damping']))
 ET.SubElement(flex,'contact',selfcollide='none',condim='3',friction='1.1 .01 .001',solref='.015 1',solimp='.9 .99 .002',internal='false')
 ET.SubElement(flex,'pin',id=' '.join(map(str,pins)))
 assets=root.find('asset')
 ET.SubElement(assets,'material',name=NAME+'_fabric',rgba='1 1 1 1',specular='.05',shininess='.02')
 for k,part in enumerate(spec['parts']):
  color=np.array(part['rgba']);color[:3]=np.where(color[:3]<=.0031308,color[:3]*12.92,1.055*color[:3]**(1/2.4)-.055)
  skin=ET.SubElement(assets,'skin',name=f'{NAME}_skin_{k}',vertex=fmt(part['vertices']),face=' '.join(str(x) for f in part['faces'] for x in f),rgba=fmt(color),material=NAME+'_fabric',group='1',inflate='0')
  nodes=np.array(part['nodes']);weights=np.array(part['weights'])
  for i in np.unique(nodes):
   vi,slot=np.where(nodes==i);bonebody='H_doll_floor' if i in pins else f'{NAME}_{i}'
   ET.SubElement(skin,'bone',body=bonebody,bindpos=fmt([0,0,0] if i in pins else pts[i]),bindquat='1 0 0 0',vertid=' '.join(map(str,vi)),vertweight=fmt(weights[vi,slot]))
 return root
