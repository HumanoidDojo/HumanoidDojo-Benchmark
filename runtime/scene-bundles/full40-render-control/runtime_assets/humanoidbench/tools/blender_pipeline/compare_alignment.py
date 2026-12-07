from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import json
R=Path(__file__).resolve().parents[2];O=R/'artifacts/blender_alignment';keys=['office','retail','factory','reference_apartment'];names=['办公室','零售店','工厂','参考公寓','V10 三居室'];rows=[]
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24)
for key,name in zip(keys,names):
 paths=[O/f'{key}_blender.png',R/'artifacts/mujoco'/f'{key}_overview.png',R/'artifacts/isaac_native'/f'{key}_overview.png'];titles=['Blender 主模型 · Cycles','同源 MuJoCo','同源 Isaac Sim · PhysX / RTX'];cells=[];canvas=Image.new('RGB',(2160,620),'#edf1f5');draw=ImageDraw.Draw(canvas)
 for i,(p,title) in enumerate(zip(paths,titles)):
  im=Image.open(p).convert('RGB');im.thumbnail((1440,1080));filename=f'{key}_{i}.jpg';im.save(O/filename,quality=94);cells.append(f'<figure><figcaption>{title}</figcaption><a href="{filename}"><img src="{filename}?v={p.stat().st_mtime_ns}"></a></figure>');im.thumbnail((720,560));canvas.paste(im,(i*720+(720-im.width)//2,50+(560-im.height)//2));draw.text((i*720+14,10),title,font=font,fill='#172537')
 canvas.save(O/f'{key}_comparison.jpg',quality=94)
 meta=json.loads((R/'isaac_assets'/key/'native_interactions.json').read_text())
 rows.append(f'<section><h2>{name}</h2><div>'+''.join(cells)+f'</div><p>{len(meta["items"])} 个原生交互目标；<a href="../../source/blender_master/{key}.blend">Blender 主文件</a> · <a href="../isaac_native/{key}_source.png">Isaac 室内 / 原机位</a></p></section>')
style='<style>body{background:#edf1f5;color:#172537;font:17px "Noto Sans CJK SC",sans-serif;margin:24px}section{background:white;padding:18px;margin:20px 0;border-radius:12px}div{display:flex;gap:12px}figure{flex:1;min-width:0;margin:0}img{width:100%}figcaption{padding:10px 0;font-weight:bold}p{line-height:1.8}@media(max-width:900px){div{display:block}}</style>'
(O/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Blender 主模型 · MuJoCo / Isaac 同源对齐</title>'+style+'<h1>Blender 主模型 → MuJoCo 与原生 Isaac Sim</h1><p>先在 Blender 建模、配置材质及物理部件，再分别导出两种引擎。办公室左柜为双开门；工厂货架补满 60 个箱位、箱体无提手，18 个料盒与 216 个零件排在单层陈列台上。补齐住宅的原有交互部件。桥接运行入口已移除。几何、布局、关节与碰撞定义对齐；渲染器和接触求解器不同，画面及动力学不保证逐像素 / 逐步一致。</p><p><a href="alignment_validation.json">同源几何与物理检查</a></p>'+''.join(rows)+'</html>',encoding='utf8')
print(O/'index.html')
