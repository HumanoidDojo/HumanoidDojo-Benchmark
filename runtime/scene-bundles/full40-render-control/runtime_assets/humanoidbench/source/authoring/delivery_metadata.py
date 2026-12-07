from pathlib import Path
import json,sys,csv,xml.etree.ElementTree as E,math,shutil,hashlib
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor';sys.path.insert(0,str(R/'work/mujoco_rebuild/runtime'))
import mujoco as mj,numpy as np
from PIL import Image,ImageDraw,ImageFont
keys=['office','retail','factory','reference_apartment','three_bedroom_v10'];labels={'office':'办公室','retail':'零售店','factory':'工业场景','reference_apartment':'住宅 A','three_bedroom_v10':'住宅 B（三居室）'}
inventory=[];summary={}
font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',24);small=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',18);titlefont=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',38)
for key in keys:
 p=V/'scenes'/key;m=mj.MjModel.from_xml_path(str(p/'scene.xml'));d=mj.MjData(m);mj.mj_forward(m,d);rt=E.parse(p/'scene.xml').getroot()
 free=[]
 for j in range(m.njnt):
  if m.jnt_type[j]!=mj.mjtJoint.mjJNT_FREE:continue
  bid=int(m.jnt_bodyid[j]);name=mj.mj_id2name(m,mj.mjtObj.mjOBJ_BODY,bid);mass=float(m.body_mass[bid]);typ='推行' if name in ['O07','F05','F06'] or 'chair' in name else '抓取/放置' if name.startswith(('O','R','F','C')) or 'pillow' in name else '可动物体'
  row={'scene':key,'body':name,'interaction':typ,'mass_kg':round(mass,4),'initial_position_m':d.xpos[bid].tolist()};free.append(row);inventory.append(row)
 summary[key]={'label':labels[key],'bodies':m.nbody,'geoms':m.ngeom,'joints':m.njnt,'free_objects':len(free),'source_xml_sha256':hashlib.sha256((p/'scene.xml').read_bytes()).hexdigest()}
 if key in ['office','retail','factory']:
  layout=json.loads((p/'layout.json').read_text(encoding='utf8'))
  for place in layout['placements']:
   b=rt.find('.//body[@name="'+place['id']+'"]')
   if b is not None:place['position_m']=list(map(float,b.get('pos','0 0 0').split()))
  if key=='factory' and not any(x['id']=='F30' for x in layout['placements']):layout['placements'].append({'id':'F30','asset':'parts_rack','position_m':[11.52,2.8,0],'rotation_z_deg':-90})
  (p/'layout.json').write_text(json.dumps(layout,ensure_ascii=False,indent=2),encoding='utf8')
  w,h,_=layout['room_m'];scale=135;im=Image.new('RGB',(int(w*scale)+180,int(h*scale)+230),'#f7f8f7');dr=ImageDraw.Draw(im);ox=85;oy=100
  def xy(x,y):return (ox+x*scale,oy+(h-y)*scale)
  dr.text((85,24),f'{labels[key]}  |  {w:g} × {h:g} m',font=titlefont,fill='#183238')
  for x in np.arange(0,w+.1,.5):dr.line([xy(x,0),xy(x,h)],fill='#e3e7e4',width=1)
  for y in np.arange(0,h+.1,.5):dr.line([xy(0,y),xy(w,y)],fill='#e3e7e4',width=1)
  dr.rectangle([xy(0,h),xy(w,0)],outline='#183238',width=5)
  draw=[]
  for place in layout['placements']:
   bid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,place['id'] if place['id']!='F30' else 'F30__parts_rack')
   if bid<0:continue
   sub={bid}
   for b in range(bid+1,m.nbody):
    if int(m.body_parentid[b]) in sub:sub.add(b)
   points=[]
   for g in range(m.ngeom):
    if int(m.geom_bodyid[g]) not in sub or m.geom_group[g]!=2:continue
    sz=m.geom_size[g].copy()
    if m.geom_type[g]==mj.mjtGeom.mjGEOM_CYLINDER:sz=np.array([sz[0],sz[0],sz[1]])
    elif m.geom_type[g]==mj.mjtGeom.mjGEOM_CAPSULE:sz=np.array([sz[0],sz[0],sz[0]+sz[1]])
    elif m.geom_type[g]==mj.mjtGeom.mjGEOM_SPHERE:sz=np.repeat(sz[0],3)
    rot=d.geom_xmat[g].reshape(3,3);extent=np.abs(rot)@sz;points.extend([d.geom_xpos[g]-extent,d.geom_xpos[g]+extent])
   if not points:continue
   lo=np.min(points,axis=0);hi=np.max(points,axis=0);area=(hi[0]-lo[0])*(hi[1]-lo[1]);draw.append((area,place,lo,hi))
  for area,place,lo,hi in sorted(draw,key=lambda x:-x[0]):
   col='#c5d4c8' if area>.25 else '#e7b673';col='#7ca5c1' if place['id']=='F30' else col
   dr.rectangle([xy(lo[0],hi[1]),xy(hi[0],lo[1])],fill=col,outline='#34515a',width=2)
   center=xy((lo[0]+hi[0])/2,(lo[1]+hi[1])/2);dr.text((center[0]-16,center[1]-12),place['id'],font=small,fill='#102c35')
  colors=['#b75135','#387591']
  for i,route in enumerate(layout['routes']):
   ps=[xy(*a) for a in route['points']];dr.line(ps,fill=colors[i%2],width=5)
   for a,b in zip(ps,ps[1:]):
    ang=math.atan2(b[1]-a[1],b[0]-a[0]);dr.polygon([b,(b[0]-15*math.cos(ang-.45),b[1]-15*math.sin(ang-.45)),(b[0]-15*math.cos(ang+.45),b[1]-15*math.sin(ang+.45))],fill=colors[i%2])
   dr.text((85,oy+h*scale+25+i*30),route['id']+'  '+route['purpose'],font=font,fill=colors[i%2])
  im.save(V/'layouts'/f'{key}_layout.png')
 else:shutil.copy2(V/'renders'/f'{key}_mujoco_plan.png',V/'layouts'/f'{key}_layout.png')
(V/'reports/physical_inventory.json').write_text(json.dumps(inventory,ensure_ascii=False,indent=2),encoding='utf8')
with (V/'reports/物料质量与交互清单.csv').open('w',encoding='utf-8-sig',newline='') as f:
 wr=csv.writer(f);wr.writerow(['场景','物体ID','交互方式','质量kg','X','Y','Z'])
 for r in inventory:wr.writerow([r['scene'],r['body'],r['interaction'],r['mass_kg'],*r['initial_position_m']])
(V/'reports/scene_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
shutil.copy2(R/'outputs/v2/data/material_sources.json',V/'reports/commercial_material_sources.json')
print('METADATA_WRITTEN',len(inventory),'free objects')
