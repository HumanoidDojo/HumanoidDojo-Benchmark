from pathlib import Path
import xml.etree.ElementTree as E,copy,json
R=Path(__file__).resolve().parents[2];V=R/'outputs/g1_dex3_indoor';P=V/'scenes/factory'
for fn in ['scene.xml','scene_g1.xml']:
 p=P/fn;r=E.parse(p).getroot()
 if r.find('.//body[@name="F11"]') is None:
  b=copy.deepcopy(r.find('.//body[@name="F08"]'));b.set('name','F11');b.set('pos','3.4 2.2 .001')
  for x in b.iter():
   if x is not b and x.get('name'):x.set('name','F11_'+x.get('name'))
  b.find('joint').set('name','F11_free');b.find('site').set('name','F11_grasp');r.find('worldbody').append(b)
 E.indent(r);E.ElementTree(r).write(p,encoding='utf-8',xml_declaration=True)
p=P/'interaction_catalog.json';c=json.loads(p.read_text(encoding='utf8'))
if not any(x['id']=='F11' for x in c['movable']):c['movable'].append({'id':'F11','body':'F11','mass_kg':.65,'grasp_site':'F11_grasp','asset':'carton'})
p.write_text(json.dumps(c,ensure_ascii=False,indent=2),encoding='utf8')
p=P/'layout.json';l=json.loads(p.read_text(encoding='utf8'))
if not any(x['id']=='F11' for x in l['placements']):l['placements'].append({'id':'F11','asset':'carton','position_m':[3.4,2.2,.001],'rotation_z_deg':0})
p.write_text(json.dumps(l,ensure_ascii=False,indent=2),encoding='utf8')
for key in ['layout.json','task_design.json']:
 p=V/'scenes/retail'/key;d=json.loads(p.read_text(encoding='utf8'))
 for t in d.get('tasks',[]):
  if t['id']=='R-H2':t['task']='先放下购物篮，再单手逐件将三个商品放到货架，最后提篮离开';t['success']='两盒一瓶全部上架；每次只抓取一个物体；提篮与取件按顺序完成。';t['objects']=['R07','R04','R20','R23','R21']
 for reset in d.get('task_resets',d.get('resets',[])):
  if reset.get('task')=='R-H2':reset['note']='将 R20、R23、R21 重置到 R07 内；篮先放在地面或暂存台，再依次取货上架。'
 p.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8')
print('F11_AND_SINGLE_HAND_TASK_UPDATED')
