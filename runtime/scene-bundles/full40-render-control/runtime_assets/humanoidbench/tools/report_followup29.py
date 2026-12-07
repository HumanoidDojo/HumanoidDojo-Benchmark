"""Reproducible review page for the follow-up Blender and engine corrections."""
from pathlib import Path
import json,shutil,html
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];O=R/'artifacts/task40_followup_20261029';old=R/'artifacts/task40_revision_20261029';layout=R/'artifacts/task40_layout_revision'
for n in ['chair','trash','pallet','reference_apartment_fruit','three_bedroom_v10_fruit']:
 if not (O/(n+'_before.png')).exists():shutil.move(O/(n+'.png'),O/(n+'_before.png'))
 shutil.copy2(old/(n+'.png'),O/(n+'.png'))
for n in ['validation.json','isaac_validation.json']:shutil.copy2(layout/n,O/n)
shutil.copy2(old/'rolling.json',O/'rolling.json');shutil.copy2(R/'artifacts/task40_detail_revision/support_contacts.json',O/'support_contacts.json');shutil.copy2(R/'artifacts/blender_alignment/alignment_validation.json',O/'alignment_validation.json')
changes=[('O05','删除多余桌面收纳箱 O12，只保留抽屉柜上的 O08。O01 胶带任务单独将 O08 摆到桌面。'),('O06','替换为 Wilkhahn 官方 AT 人体工学椅 3DS 原始网格，保留气杆、腰背支撑、扶手和五星脚；配置可转向脚轮与连续轮轴。'),('O10','板擦长边与机器人前进方向平行，Robot 字样仍采用接触擦除。'),('I07 / I10','共享码垛台面从 34.4 cm 降为 22.4 cm；箱子随台面下降，仍由码垛支撑。'),('两套住宅','踏板伸出量从 12.5 cm 缩至 6 cm，保留脚踏开盖联动。'),('H06 / H09','地面玩偶初始直立；放到床上或收纳箱后不要求直立。'),('H08','删除额外小托板，水果移到冰箱原有隔板上；两套住宅均测得水果与冰箱隔板接触。')]
rows=json.loads((O/'validation.json').read_text());bad=[r for r in rows if r['initial_penetrations_over_2mm'] or r['after_0_3s_penetrations_over_2mm']];sup=json.loads((O/'support_contacts.json').read_text());unsupported=[r for r in sup if r['unsupported_at_1mm']]
assert len(rows)==50 and not bad,bad
assert len(sup)==55 and not unsupported,unsupported
text=''.join(f'<li><b>{a}</b>：{b}</li>' for a,b in changes)
page=f'''<!doctype html><meta charset="utf-8"><title>任务场景细节修订 · 2026-10-29</title><style>body{{margin:32px auto;max-width:1450px;padding:0 20px;background:#111a23;color:#e6ecf3;font:17px/1.7 sans-serif}}h1,h2{{line-height:1.3}}a{{color:#8ac9ff}}section{{background:#1c2935;padding:20px;margin:24px 0;border-radius:14px}}.grid{{display:grid;grid-template-columns:1fr 1fr;gap:16px}}img{{width:100%;border-radius:8px}}figure{{margin:0}}small{{color:#bccad6}}</style><h1>任务场景细节修订</h1><p>Blender 主文件 → MuJoCo 物理 → Isaac Sim 渲染。同源资产，真实引擎截图。</p><ul>{text}</ul><p>验证：50/50 任务配置初始及 0.3 秒稳定检查无超过 2 mm 穿模；55/55 默认/任务配置无未支撑动态物体（1 mm 接触检查）。这些是布局与机构测试，不代表 G1 已完成所有操作任务。</p><p><a href="../../source/external/wilkhahn_at/source.json">椅子来源与适配记录</a> · <a href="https://www.wilkhahn.com/en-us/products/task-chairs-office-chairs/at/">Wilkhahn 官方模型页面</a> · <a href="checks.json">尺寸及真实隔板接触数据</a> · <a href="rolling.json">机械推力测试</a> · <a href="../scenes_tasks_atlas/index.html">五场景与全部任务图集</a></p>'''
for n,title in [('chair','O06：厂商原始椅子模型'),('trash','缩短垃圾桶踏板'),('pallet','降低码垛'),('reference_apartment_fruit','参考公寓：原有隔板支撑水果'),('three_bedroom_v10_fruit','三居室：原有隔板支撑水果')]:
 page+=f'<section><h2>{title}</h2><div class="grid"><figure><figcaption>修改前 · MuJoCo</figcaption><img src="{n}_before.png"></figure><figure><figcaption>修改后 · MuJoCo</figcaption><img src="{n}.png"></figure></div></section>'
page+='<section><h2>新椅子正面细节</h2><img style="max-width:1000px" src="chair_front.png"></section>'
for sc,t in [('office','O05'),('office','O06'),('office','O10'),('factory','I07'),('reference_apartment','H06'),('three_bedroom_v10','H08')]:
 page+=f'<section><h2>{sc} / {t}</h2><div class="grid"><figure><figcaption>MuJoCo</figcaption><img src="../task40_layout_revision/{sc}_{t}/mujoco.png"></figure><figure><figcaption>Isaac Sim</figcaption><img src="../task40_layout_revision/{sc}_{t}/isaac.png"></figure></div></section>'
page+='<section><h2>Blender 源文件</h2>'+''.join(f'<p><a href="../../source/blender_master/{s}.blend">{s}.blend</a></p>' for s in ['office','factory','reference_apartment'])+'</section>'
(O/'index.html').write_text(page)
font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',32);sheet=Image.new('RGB',(1800,4*735),(18,27,36));d=ImageDraw.Draw(sheet)
for j,(n,title) in enumerate([('chair','O06：简化模型 → Wilkhahn 原始 CAD'),('trash','踏板缩短至伸出 6 cm'),('pallet','码垛降至 22.4 cm'),('reference_apartment_fruit','水果放到原有冰箱隔板')]):
 d.text((20,j*735+12),title,font=font,fill='white')
 for k,suffix in enumerate(['_before','']):sheet.paste(Image.open(O/(n+suffix+'.png')).resize((900,675)),(k*900,j*735+60))
sheet.save(O/'comparison.jpg',quality=93)
# Keep the previously open page discoverable, without deleting its historical review.
p=old/'index.html';s=p.read_text();banner='<p style="padding:20px;background:#22475d"><a style="color:white" href="../task40_followup_20261029/index.html">查看最新修订：官方人体工学椅、原隔板水果、低码垛、短踏板 →</a></p>'
if '查看最新修订：官方人体工学椅' not in s:p.write_text(banner+s)
print(O/'index.html')
