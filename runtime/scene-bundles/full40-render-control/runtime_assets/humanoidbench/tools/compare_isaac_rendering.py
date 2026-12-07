from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
R=Path(__file__).resolve().parents[1];O=R/'artifacts/isaacsim_comparison';O.mkdir(exist_ok=True)
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',22)
keys=['office','retail','factory','reference_apartment'];rows=[];gallery=[]
contact=Image.new('RGB',(1500,800),'#e9edf2');cd=ImageDraw.Draw(contact)
for i,key in enumerate(keys):
 original=next((R/'source/original_blender').rglob(key+('_v2_4k.png' if key in keys[:3] else '_4k.png')))
 paths=[R/'artifacts/mujoco'/f'{key}_overview.png',R/'artifacts/isaacsim'/f'{key}_overview.png',original]
 titles=['之前：MuJoCo','现在：Isaac Sim RTX 路径追踪','原始 Blender 效果参考']
 canvas=Image.new('RGB',(2160,640),'#e9edf2');d=ImageDraw.Draw(canvas);cells=[]
 for col,(src,title) in enumerate(zip(paths,titles)):
  im=Image.open(src).convert('RGB');im.thumbnail((1440,1200));name=f'{key}_{col}.jpg';im.save(O/name,quality=94)
  im.thumbnail((720,580));canvas.paste(im,(col*720+(720-im.width)//2,45+(580-im.height)//2));d.text((col*720+15,10),title,font=font,fill='#172537')
  cells.append(f'<figure><figcaption>{title}</figcaption><a href="{name}"><img src="{name}"></a></figure>')
 canvas.save(O/f'{key}_comparison.jpg',quality=94)
 rows.append(f'<section><h2>{key}</h2><div>'+''.join(cells)+'</div></section>')
 gallery.append(f'<section><h2>{key}</h2><div><figure><figcaption>RTX 总览</figcaption><img src="{key}_overview.png"></figure><figure><figcaption>RTX 俯视</figcaption><img src="{key}_top.png"></figure></div><p><a href="{key}_g1_overview.png">G1 + Dex3 版本</a></p></section>')
 im=Image.open(paths[1]).convert('RGB');im.thumbnail((500,360));x=i%3*500;y=i//3*400;contact.paste(im,(x,y+30));cd.text((x+10,y+5),key,fill='black')
style='<style>body{background:#edf1f5;color:#172537;font:16px "Noto Sans CJK SC",sans-serif;margin:24px}section{background:white;padding:18px;margin:20px 0;border-radius:12px}div{display:flex;gap:12px}figure{flex:1;min-width:0;margin:0}img{width:100%}figcaption{padding:10px 0;font-weight:bold}p{line-height:1.8}@media(max-width:900px){div{display:block}}</style>'
(O/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Isaac Sim RTX 对比</title>'+style+'<h1>五套场景 · Isaac Sim RTX 渲染</h1><p><a href="../isaac_native/index.html">新增：原始 Blender 直接导入 Isaac / PhysX · 五场景对比</a></p><p>当前画面由本机 Isaac Sim 5.1 / RTX 4090 实际渲染。USD PBR 材质、法线/粗糙度贴图、面积光与路径追踪间接光；各渲染器的机位、色调映射不同，原始 Blender 图也可能有布局差异，供视觉参考。现有交互物理通过 MuJoCo → USD 姿态同步保留，未迁移成 PhysX 动力学。</p>'+''.join(rows)+'</html>',encoding='utf8')
(R/'artifacts/isaacsim/index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Isaac Sim 五场景</title>'+style+'<h1>Isaac Sim RTX · 五套场景</h1><p><a href="../isaac_native/index.html">新增：原始 Blender 直接导入 Isaac / PhysX · 五场景对比</a></p><p><a href="../isaacsim_comparison/index.html">查看 MuJoCo / Isaac Sim / 原始 Blender 对比</a></p>'+''.join(gallery)+'</html>',encoding='utf8')
contact.save(O/'five_scenes.jpg',quality=94)
print(O/'index.html')
