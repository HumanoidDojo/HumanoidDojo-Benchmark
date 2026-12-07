"""Compare actual native PhysX viewer captures with prior bridge and Blender reference."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import json
R=Path(__file__).resolve().parents[1];O=R/'artifacts/isaac_native';O.mkdir(exist_ok=True)
keys=['office','retail','factory','reference_apartment']
names=['办公室','零售店','工厂','参考公寓','V10 三居室']
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',23)
rows=[];contact=Image.new('RGB',(1500,820),'#edf1f5');draw=ImageDraw.Draw(contact)
for i,(key,name) in enumerate(zip(keys,names)):
 original=next((R/'source/original_blender').rglob(key+('_v2_4k.png' if i<3 else '_4k.png')))
 paths=[R/'artifacts/isaacsim'/f'{key}_overview.png',O/f'{key}_overview.png',original]
 titles=['之前：仿真模型 → Isaac RTX','新增：原始 Blender → USD → Isaac RTX','原包 Blender 效果参考']
 cells=[]
 for j,(src,title) in enumerate(zip(paths,titles)):
  im=Image.open(src).convert('RGB');im.thumbnail((1440,1080));filename=f'{key}_compare_{j}.jpg';im.save(O/filename,quality=94)
  cells.append(f'<figure><figcaption>{title}</figcaption><a href="{filename}"><img src="{filename}"></a></figure>')
 data=json.loads((R/'isaac_assets'/key/'native_interactions.json').read_text())
 report=json.loads((O/f'{key}_validation.json').read_text())
 failed=[t['id'] for t in report['tests'] if t.get('responded') is False]
 rows.append(f'<section><h2>{name}</h2><div>'+''.join(cells)+f'</div><p>{len(data["items"])} 个原生交互对象；相对后期仿真目录，源文件未匹配 {len(data["source_unmatched"])} 项。<a href="{key}_top.png">原生俯视图</a> · <a href="{key}_validation.json">验证记录</a></p>'+(f'<p>关节响应待调：{", ".join(failed)}</p>' if failed else '')+'</section>')
 im=Image.open(paths[1]).convert('RGB');im.thumbnail((500,365));x=i%3*500;y=i//3*410;contact.paste(im,(x+(500-im.width)//2,y+40));draw.text((x+10,y+5),name,font=font,fill='#172537')
style='<style>body{background:#edf1f5;color:#172537;font:16px "Noto Sans CJK SC",sans-serif;margin:24px}section{background:white;padding:18px;margin:20px 0;border-radius:12px}div{display:flex;gap:12px}figure{flex:1;min-width:0;margin:0}img{width:100%}figcaption{padding:10px 0;font-weight:bold}p{line-height:1.8}@media(max-width:900px){div{display:block}}</style>'
(O/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>原始 Blender 直连 Isaac Sim</title>'+style+'<h1>原始 Blender → USD → Isaac Sim / PhysX</h1><p><a href="../isaac_material_revision/index.html">最新：床品颜色、光照与光泽修正前后对比</a></p><p>中列由本机 Isaac Sim 5.1 实际渲染，直接使用原始 Blender 导出的几何与 USD 支持的 PBR 材质；运行时无 MuJoCo 姿态桥接。默认隐藏天花板，V 键恢复。机位、光照、色调映射与 Blender 不同，不能视为逐像素复现。原始文件缺少部分后期加入的资产，旧入口和机器人版本仍可使用。</p>'+''.join(rows)+'</html>',encoding='utf8')
contact.save(O/'five_scenes.jpg',quality=94)
print(O/'index.html')
