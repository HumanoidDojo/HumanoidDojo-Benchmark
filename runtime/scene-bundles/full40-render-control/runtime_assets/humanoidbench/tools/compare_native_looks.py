"""Three-column actual-render comparison, with unchanged source Blender reference."""
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];O=R/'artifacts/isaac_material_revision'
keys=['office','retail','factory','reference_apartment'];names=['办公室','零售店','工厂','参考公寓','V10 三居室'];rows=[]
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',24)
for i,(key,name) in enumerate(zip(keys,names)):
 original=next((R/'source/original_blender').rglob(key+('_v2_4k.png' if i<3 else '_4k.png')))
 paths=[O/'before'/f'{key}_overview.png',R/'artifacts/isaac_native'/f'{key}_overview.png',original]
 titles=['修正前 · Isaac','修正后 · Isaac 实际渲染','原始 Blender 参考']
 canvas=Image.new('RGB',(2160,630),'#edf1f5');draw=ImageDraw.Draw(canvas);cells=[]
 for j,(p,title) in enumerate(zip(paths,titles)):
  im=Image.open(p).convert('RGB');im.thumbnail((1440,1080));filename=f'{key}_{j}.jpg';im.save(O/filename,quality=95)
  cells.append(f'<figure><figcaption>{title}</figcaption><a href="{filename}"><img src="{filename}"></a></figure>')
  im.thumbnail((720,570));canvas.paste(im,(j*720+(720-im.width)//2,50+(570-im.height)//2));draw.text((j*720+15,10),title,font=font,fill='#182a3c')
 canvas.save(O/f'{key}_comparison.jpg',quality=95)
 source_image=R/'artifacts/isaac_native'/f'{key}_source.png'
 if source_image.exists():
  im=Image.open(source_image).convert('RGB');im.thumbnail((1440,1080));im.save(O/f'{key}_source.jpg',quality=95)
  cells.append(f'<figure><figcaption>Isaac · Blender 原机位</figcaption><a href="{key}_source.jpg"><img src="{key}_source.jpg"></a></figure>')
 rows.append(f'<section><h2>{name}</h2><div>'+''.join(cells)+f'</div><p><a href="../isaac_native/{key}_top.png">修正后俯视图</a></p></section>')
style='<style>body{background:#edf1f5;color:#172537;font:17px "Noto Sans CJK SC",sans-serif;margin:24px}section{background:white;padding:18px;margin:20px 0;border-radius:12px}div{display:flex;gap:12px}figure{flex:1;min-width:0;margin:0}img{width:100%}figcaption{padding:10px 0;font-weight:bold}p{line-height:1.8}@media(max-width:900px){div{display:block}}</style>'
(O/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Isaac 颜色、光照与光泽修正</title>'+style+'<h1>五场景 · 颜色、光照与光泽修正</h1><p>恢复 Blender 颜色混合节点的烘焙底色，修复床品与沙发褪色；恢复 UV 缩放、切线法线、源材质粗糙度和金属度。按原工程灯位、面积、朝向、冷暖色重建照明，并校准 RTX 强度。修正后与原机位画面由 Isaac Sim 路径追踪实际渲染，交互窗口默认使用相同渲染模式。Blender 与 Isaac 的相机、色调映射、透明材质仍有差异，未宣称逐像素一致。</p>'+''.join(rows)+'</html>',encoding='utf8')
print(O/'index.html')
