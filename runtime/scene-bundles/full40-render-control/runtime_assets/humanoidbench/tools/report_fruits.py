from pathlib import Path
import json,shutil
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];O=R/'artifacts/fruit_revision_20261029'
support=json.loads((R/'artifacts/task40_detail_revision/support_contacts.json').read_text());assert not any(r['unsupported_at_1mm'] for r in support)
rows=json.loads((R/'artifacts/task40_layout_revision/validation.json').read_text());assert not any(r['initial_penetrations_over_2mm'] or r['after_0_3s_penetrations_over_2mm'] for r in rows)
page='''<!doctype html><meta charset="utf-8"><title>五种水果 · Blender / MuJoCo / Isaac Sim</title><style>body{max-width:1440px;margin:30px auto;padding:0 24px;background:#15202a;color:#edf1f5;font:18px/1.7 sans-serif}a{color:#8dceff}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}img{width:100%;border-radius:12px}section{margin:32px 0}figure{margin:0}small{color:#aebdca}</style><h1>五种可抓取水果</h1><p>苹果、梨、橙子、柠檬、香蕉。细化外形、果梗、叶片、果皮斑点和光泽；两套住宅均放置在原有冰箱隔板上。每种水果为独立物体，质量 110–180 g，具有摩擦与碰撞体。H08：打开冰箱，取出苹果放进水池。</p><p>Blender 源文件统一导出两个引擎。图中开门仅用于检查资产，非机器人执行结果。Isaac 特写使用临时补光以查看果皮细节，任务环境光照保持原设置。50 个任务配置无超过 2 mm 穿模，55 个默认/任务配置通过 1 mm 支撑检查。</p><p><a href="../../asset_library/fruits/fruits.blend">水果 Blender 资产库</a> · <a href="../../asset_library/fruits/index.json">质量与资产记录</a> · <a href="../scenes_tasks_atlas/index.html">五场景与任务图集</a></p>'''
for sc,title in [('reference_apartment','参考公寓')]:
 page+=f'<section><h2>{title}</h2><div class="grid"><figure><figcaption>MuJoCo</figcaption><img src="{sc}_mujoco.png"></figure><figure><figcaption>Isaac Sim</figcaption><img src="{sc}_isaac.png"></figure></div></section>'
 follow=R/'artifacts/task40_followup_20261029'/f'{sc}_fruit.png';shutil.copy2(O/f'{sc}_mujoco.png',follow)
(O/'index.html').write_text(page)
p=R/'artifacts/task40_followup_20261029/index.html';s=p.read_text();banner='<p style="background:#24533d;padding:20px"><a href="../fruit_revision_20261029/index.html">最新水果细化：苹果、梨、橙子、柠檬、香蕉，查看双引擎特写 →</a></p>'
if '最新水果细化：' not in s:p.write_text(banner+s)
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',30);im=Image.new('RGB',(1800,1450),(21,32,42));d=ImageDraw.Draw(im)
for j,(sc,title) in enumerate([('reference_apartment','参考公寓')]):
 d.text((20,j*725+8),title+'    MuJoCo / Isaac Sim',font=font,fill='white')
 for k,engine in enumerate(['mujoco','isaac']):im.paste(Image.open(O/f'{sc}_{engine}.png').resize((900,675)),(k*900,j*725+50))
im.save(O/'fruits_comparison.jpg',quality=94);print(O/'index.html')
