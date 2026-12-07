from pathlib import Path
import json,shutil
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];O=R/'artifacts/material_bake_comparison';O.mkdir(exist_ok=True)
keys=['office','retail','factory','reference_apartment'];labels=['办公室','零售店','工厂','参考公寓','V10 三居室']
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23)
sections=[];summaries=[]
for key,label in zip(keys,labels):
 before=R/'artifacts/materials_before'/f'{key}_overview.png';after=R/'artifacts/mujoco'/f'{key}_overview.png'
 original=next((R/'source/original_blender').rglob(key+('_v2_4k.png' if key in keys[:3] else '_4k.png')))
 paths=[before,after,original];names=['MuJoCo 烘焙前（同机位）','MuJoCo 烘焙后（同机位）','原包 Blender 效果参考（不同机位）']
 canvas=Image.new('RGB',(2160,670),'#e9edf2');draw=ImageDraw.Draw(canvas)
 cells=[]
 for i,(path,title) in enumerate(zip(paths,names)):
  dest=O/f'{key}_{i}.jpg';im=Image.open(path).convert('RGB');im.thumbnail((1600,1400));im.save(dest,quality=93)
  im.thumbnail((720,600));canvas.paste(im,(i*720+(720-im.width)//2,55+(600-im.height)//2));draw.text((i*720+12,12),title,font=font,fill='#172537')
  cells.append(f'<figure><figcaption>{title}</figcaption><a href="{dest.name}"><img src="{dest.name}"></a></figure>')
 canvas.save(O/f'{key}_comparison.jpg',quality=94)
 # Texture crops expose the material change which is subtle in a full-room view.
 crop=Image.new('RGB',(1200,500),'#e9edf2')
 for i,path in enumerate([before,after]):
  im=Image.open(path).convert('RGB');w,h=im.size
  im=im.crop((int(w*.30),int(h*.30),int(w*.72),int(h*.72)));im.thumbnail((600,470));crop.paste(im,(i*600,28))
 ImageDraw.Draw(crop).text((10,2),'Before / After - same central crop',fill='black');crop.save(O/f'{key}_detail.jpg',quality=95)
 d=json.loads((R/'textures_baked'/key/'manifest.json').read_text());baked=sum('texture' in x for x in d['materials'].values());normals=sum(bool(x.get('normal')) for x in d['materials'].values())
 summaries.append({'scene':key,'unique_baked_materials':baked,'normal_maps':normals,'method':d['method']})
 sections.append(f'<section><h2>{label}</h2><div class="row">'+''.join(cells)+f'</div><details><summary>展开同机位局部对比</summary><img class="detail" src="{key}_detail.jpg"></details></section>')
(O/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Blender 材质烘焙 → MuJoCo</title><style>body{font-family:"Noto Sans CJK SC",sans-serif;background:#edf1f5;color:#172537;margin:28px}section{background:white;padding:18px;margin:24px 0;border-radius:12px}.row{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}figure{margin:0}img{width:100%}figcaption{padding:10px;font-weight:bold}.detail{max-width:1200px}p{max-width:1100px;line-height:1.8}@media(max-width:900px){.row{grid-template-columns:1fr}}</style><h1>五套场景 · 原始 Blender 材质烘焙对比</h1><p>左、中为相同 MuJoCo 光照与相机；右侧为压缩包原有 Blender 效果图，机位和部分场景布置不同，仅作外观参考。点击图片查看大图。</p><p>从五个原始 .blend 读取材质节点，Cycles 烘焙底色和切线法线；将微小凹凸近似为低强度底色细节，金属/粗糙度转成 MuJoCo 高光参数。未烘焙场景固定阴影，玻璃保留原透明材质。保留当前地板压暗配色和交互；不是 Blender 全局光照、折射或原生 PBR 的完整复现。商业场景原先已经有底色贴图，因此全景变化较小。</p>'''+''.join(sections)+'</html>',encoding='utf8')
(O/'summary.json').write_text(json.dumps(summaries,ensure_ascii=False,indent=2))
print(summaries)

canvas=Image.new('RGB',(1500,640),'#e9edf2');draw=ImageDraw.Draw(canvas)
for i,key in enumerate(keys):
 im=Image.open(R/'artifacts/mujoco'/f'{key}_overview.png');im.thumbnail((500,290));x=i%3*500;y=i//3*320;canvas.paste(im,(x,y+25));draw.text((x+8,y+5),key,fill='black')
canvas.save(R/'artifacts/five_scenes_preview.jpg')
