"""Current scene overview and 40 task views, preserving both home variants."""
import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json,hashlib,html,shutil
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageOps
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv
O=R/'artifacts/scenes_tasks_atlas';I=O/'images';I.mkdir(parents=True,exist_ok=True)
labels={'reference_apartment':'参考公寓','office':'办公室','retail':'零售','factory':'工厂'}
import argparse
parser=argparse.ArgumentParser();parser.add_argument('--scene',choices=list(labels),help='Refresh only this scene; retain other scene images');args=parser.parse_args()
tasks=json.loads((R/'tasks/catalog40.json').read_text())['tasks'];records=json.loads((R/'artifacts/task40_layout_revision/validation.json').read_text());sync=json.loads((R/'artifacts/task40_layout_revision/isaac_validation.json').read_text())
for scene in labels:
 if args.scene and scene!=args.scene:continue
 with SceneEnv(scene) as e:Image.fromarray(e.render(width=1440,height=1080)).save(I/f'{scene}_overview.jpg',quality=94)
for t in tasks:
 for sc in t['scenes']:
  if args.scene and sc!=args.scene:continue
  rec=next(r for r in records if r['scene']==sc and r['task']==t['id']);sha=hashlib.sha256((R/'source/blender_master'/f'{sc}.blend').read_bytes()).hexdigest();assert rec['source_sha256']==sha,(sc,t['id'],'stale MuJoCo')
  sr=next(r for r in sync if r['scene']==sc and r['task']==t['id']);assert sr['source_sha256']==sha,(sc,t['id'],'stale Isaac')
  for engine in ['isaac','mujoco']:
   src=R/'artifacts/task40_layout_revision'/f'{sc}_{t["id"]}'/f'{engine}.png';Image.open(src).convert('RGB').save(I/f'{sc}_{t["id"]}_{engine}.jpg',quality=94)
fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def font(n):return ImageFont.truetype(fontpath,n)
def wrap(s,n):return [s[i:i+n] for i in range(0,len(s),n)]
W=3200;canvas=Image.new('RGB',(W,8860),'#e9eef3');d=ImageDraw.Draw(canvas)
d.rectangle((0,0,W,240),fill='#142d40');d.text((50,30),'四套场景 × 四十个任务',font=font(72),fill='white');d.text((50,135),'当前 Blender 资产版本 | 场景总览：MuJoCo | 任务操作侧视角：Isaac Sim',font=font(34),fill='#d8e6ef');d.text((50,190),'任务图为 G1 初始操作视角，不表示完整执行或成功；家庭任务采用参考公寓。',font=font(30),fill='#d8e6ef')
def picture(src,box):
 im=Image.open(src).convert('RGB');im=ImageOps.contain(im,(box[2],box[3]));canvas.paste(im,(box[0]+(box[2]-im.width)//2,box[1]+(box[3]-im.height)//2))
for i,(sc,label) in enumerate(labels.items()):
 x=40+(i%3)*1050;y=270+(i//3)*700
 d.rounded_rectangle((x,y,x+1025,y+675),radius=18,fill='white');d.text((x+22,y+12),label,font=font(40),fill='#142d40');picture(I/f'{sc}_overview.jpg',(x+15,y+75,995,580))
d.text((2180,1080),'40 个任务编号',font=font(55),fill='#142d40');d.text((2180,1170),'40 个场景任务组合',font=font(38),fill='#425b70');d.text((2180,1250),'H 家庭 / O 办公 / R 零售 / I 工业',font=font(30),fill='#425b70')
for col,prefix in enumerate('HORI'):
 for row in range(10):
  t=next(t for t in tasks if t['id']==f'{prefix}{row+1:02}');x=35+col*795;y=1740+row*705
  d.rounded_rectangle((x,y,x+775,y+680),radius=14,fill='white');d.text((x+18,y+14),f'{t["id"]}  {t["domain"]} · {t["difficulty"]}难度',font=font(34),fill='#142d40')
  for j,line in enumerate(wrap(('台灯桌小熊入箱，再抱箱到书桌' if t['id']=='H09' else t['instruction']),22)):d.text((x+18,y+68+j*36),line,font=font(29),fill='#253a49')
  if False:
   for j,sc in enumerate(t['scenes']):
    picture(I/f'{sc}_{t["id"]}_isaac.jpg',(x+15+j*378,y+205,367,330));d.text((x+22+j*378,y+545),labels[sc],font=font(27),fill='#425b70')
  else:
   sc=t['scenes'][0];picture(I/f'{sc}_{t["id"]}_isaac.jpg',(x+15,y+160,745,490))
canvas.save(O/'four_scenes_40_tasks.png');canvas.save(O/'four_scenes_40_tasks.jpg',quality=94)
preview=canvas.copy();preview.thumbnail((1100,3100));preview.save(O/'preview.jpg',quality=90)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四套场景与 40 个任务</title><style>*{box-sizing:border-box}body{margin:0;background:#e9eef3;color:#182e40;font:17px/1.7 system-ui,"Noto Sans CJK SC",sans-serif}header{background:#142d40;color:white;padding:32px max(24px,4vw)}main{max-width:1800px;margin:auto;padding:24px}.scenes,.tasks{display:grid;grid-template-columns:repeat(3,1fr);gap:20px}article,figure{margin:0;padding:18px;border-radius:12px;background:white}img{width:100%;display:block;border-radius:6px}a{color:#267bb2}header a{color:#a8ddff}nav{position:sticky;top:0;background:#e9eef3ed;padding:12px;z-index:1;display:flex;gap:12px;flex-wrap:wrap}button,input,select{font:inherit;padding:7px 12px;border:1px solid #b5c4d0;border-radius:6px}h2{margin-top:36px}h3{margin:0 0 10px}.variant{margin:12px 0}.tag{font-size:14px;color:#50687a}dialog{border:0;border-radius:10px;max-width:94vw;background:#142d40;color:white}dialog img{max-height:85vh;width:auto;max-width:90vw}dialog::backdrop{background:#000c}[hidden]{display:none!important}@media(max-width:1000px){.scenes,.tasks{grid-template-columns:repeat(2,1fr)}}@media(max-width:650px){.scenes,.tasks{grid-template-columns:1fr}}</style><header><h1>四套场景与 40 个任务</h1><p>最新资产版本整合。家庭任务采用参考公寓，共 4 套环境、40 个任务。</p><p>任务图片为 G1 初始操作侧视角，尚非完整执行成功截图。已按当前房间布局重新取景，优先展示机器人与操作物体；跨区域终点请结合场景总览查看。MuJoCo 与 Isaac 使用一致的相机位置及 50° 垂直视野。</p><a download href="four_scenes_40_tasks.png">下载高清 PNG 长图</a> · <a download href="four_scenes_40_tasks.jpg">下载 JPG 长图</a></header><main><p><a href="../layout_editor/index.html">手动布局编辑：移动、旋转、删除、保存到 Blender →</a></p><p><a href="../doll_proportions/index.html">玩偶外观记录（H04 已恢复正常比例） →</a></p><p><a href="../prone_puppy/index.html">H06 / H09：Blender 细化趴姿小狗与双引擎近景 →</a></p><p><a href="../h04_r05_revision/index.html">H04 正常比例 / R05 货柜降低 5 厘米 →</a></p><h2>4 套场景总览 · MuJoCo</h2><div class="scenes">'''
for sc,label in labels.items():page+=f'<figure><h3>{label}</h3><img src="images/{sc}_overview.jpg" alt="{label}全景"></figure>'
page+='</div><h2>40 个任务 · G1 操作视角</h2><nav><select id="domain"><option value="">全部类别</option>'+''.join(f'<option>{s}</option>' for s in ['家庭','办公','零售','工业'])+'</select><input id="query" placeholder="任务编号或任务名称"><select id="engine"><option value="isaac">Isaac Sim</option><option value="mujoco">MuJoCo</option></select><span id="count"></span></nav><div class="tasks">'
for t in tasks:
 page+=f'<article data-domain="{t["domain"]}" data-text="{html.escape(t["id"]+t["instruction"],quote=True)}"><h3>{t["id"]} · {html.escape(t["instruction"])}</h3><span class="tag">{t["domain"]} · {t["difficulty"]}难度 · 初始操作视角</span>'
 for sc in t['scenes']:page+=f'<div class="variant"><div>{labels[sc]}</div><small>{t.get("scene_overrides",{}).get(sc,{}).get("instruction",t["instruction"])}</small><img loading="lazy" data-base="images/{sc}_{t["id"]}" src="images/{sc}_{t["id"]}_isaac.jpg" alt="{t["id"]} {labels[sc]}"></div>'
 page+='</article>'
page+='''</div></main><dialog id="zoom"><button onclick="zoom.close()">关闭 / Esc</button><img id="large"></dialog><script>const domain=document.querySelector('#domain'),query=document.querySelector('#query'),engine=document.querySelector('#engine');function update(){let n=0;document.querySelectorAll('article').forEach(a=>{a.hidden=!!((domain.value&&a.dataset.domain!==domain.value)||!a.dataset.text.toLowerCase().includes(query.value.toLowerCase()));if(!a.hidden)n++});document.querySelector('#count').textContent=n+' / 40 个任务'}domain.onchange=query.oninput=update;engine.onchange=()=>document.querySelectorAll('[data-base]').forEach(i=>i.src=i.dataset.base+'_'+engine.value+'.jpg');document.querySelectorAll('main img').forEach(i=>i.onclick=()=>{document.querySelector('#large').src=i.src;document.querySelector('#zoom').showModal()});update();</script></html>'''
(O/'index.html').write_text(page);(O/'manifest.json').write_text(json.dumps({'task_count':len(tasks),'variant_count':sum(len(t['scenes']) for t in tasks),'scene_count':len(labels),'image_scope':'current task initial operation-side views, not successful execution frames','tasks':tasks},ensure_ascii=False,indent=2));print(O/'index.html')
