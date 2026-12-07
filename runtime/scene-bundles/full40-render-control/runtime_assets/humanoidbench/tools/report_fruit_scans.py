from pathlib import Path
import json
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];O=R/'artifacts/fruit_scan_revision_20261029'
contacts=json.loads((O/'fruit_contacts.json').read_text());assert len(contacts)==10
layout=json.loads((R/'artifacts/task40_layout_revision/validation.json').read_text());homes=[r for r in layout if r.get('scene') in ['reference_apartment']];assert len(homes)==20
assert not any(r['initial_penetrations_over_2mm'] or r['after_0_3s_penetrations_over_2mm'] for r in homes)
support=json.loads((R/'artifacts/task40_detail_revision/support_contacts.json').read_text());assert not any(r['unsupported_at_1mm'] for r in support)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>实物扫描水果 · 前后对比</title><style>body{max-width:1500px;margin:32px auto;padding:0 24px;background:#14212b;color:#edf2f6;font:18px/1.8 system-ui,sans-serif}a{color:#9cd3ff}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}img{width:100%;border-radius:10px}figure{margin:0}section{margin:40px 0}small{color:#bdccd6}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style><h1>水果：实物扫描替换与材质细化</h1><p>苹果、梨、柠檬替换为 ambientCG 的 CC0 摄影测量模型，保留实物不对称轮廓、真实果梗和 2K 果皮色彩、法线、粗糙度贴图。橙子和香蕉仍是程序化模型，本次细化颜色变化、果皮纹理与粗糙度，未标作扫描资产。</p><p>两套住宅的 Blender 主场景已更新，并重新导出 MuJoCo 与 Isaac；水果具有独立质量、摩擦和简化碰撞体，H08：打开冰箱，取出苹果放进水池。10 个水果均在 1 秒物理仿真后接触原有冰箱隔板；20 个家庭任务配置通过初始及 0.3 秒稳定后穿模检查（阈值 2 mm）。这些检查不代表 G1 已完成抓取。</p><p>前后 Isaac 图使用相同视角与临时检查补光；冰箱门打开仅用于查看资产。任务环境光照未修改。MuJoCo 使用色彩贴图，法线及逐像素粗糙度细节主要体现在 Blender / Isaac 中。</p><p><a href="../../asset_library/fruits/fruits.blend">下载 Blender 水果资产库</a> · <a href="../../source/external/fruit_scans/provenance.json">资产来源与校验信息</a> · <a href="fruit_contacts.json">隔板接触记录</a> · <a href="../scenes_tasks_atlas/index.html">五场景与任务图集</a></p>'''
for sc,title in [('reference_apartment','参考公寓')]:
 page+=f'<section><h2>{title}</h2><div class="grid"><figure><figcaption>上一版 · Isaac</figcaption><img src="{sc}_isaac_before.png"></figure><figure><figcaption>本次 · Isaac</figcaption><img src="{sc}_isaac.png"></figure><figure><figcaption>本次 · MuJoCo</figcaption><img src="{sc}_mujoco.png"></figure><figure><figcaption>扫描水果近景 · Isaac</figcaption><img src="{sc}_detail.png"></figure></div></section>'
page+='<p>扫描来源：<a href="https://ambientcg.com/view?id=3DApple002">苹果</a> · <a href="https://ambientcg.com/view?id=3DPear004">梨</a> · <a href="https://ambientcg.com/view?id=3DLemon001">柠檬</a>（CC0；非 Poly Haven）。</p></html>'
(O/'index.html').write_text(page)
p=R/'artifacts/fruit_revision_20261029/index.html';s=p.read_text();banner='<p style="background:#24533d;padding:20px"><a href="../fruit_scan_revision_20261029/index.html">最新：实物扫描水果替换，查看同视角前后对比 →</a></p>'
if 'fruit_scan_revision_20261029' not in s:p.write_text(banner+s)
f=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',28);im=Image.new('RGB',(1800,1450),(20,33,43));d=ImageDraw.Draw(im)
for j,(sc,title) in enumerate([('reference_apartment','参考公寓')]):
 d.text((20,j*725+8),title+'：左为上一版 / 右为扫描替换版（Isaac 实际渲染）',font=f,fill='white')
 for k,suffix in enumerate(['isaac_before','isaac']):im.paste(Image.open(O/f'{sc}_{suffix}.png').resize((900,675)),(k*900,j*725+50))
im.save(O/'comparison.jpg',quality=94)
print(O/'index.html')
