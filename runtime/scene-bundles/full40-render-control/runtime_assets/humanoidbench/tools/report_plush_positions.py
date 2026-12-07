import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/plush_position_revision';rows=json.loads((R/'artifacts/task40_layout_revision/validation.json').read_text());sync=json.loads((R/'artifacts/task40_layout_revision/isaac_validation.json').read_text())
for sc in ['reference_apartment','office']:
 sha=hashlib.sha256((R/'source/blender_master'/f'{sc}.blend').read_bytes()).hexdigest()
 for r in [x for x in rows if x['scene']==sc]:assert r['source_sha256']==sha and not r['initial_penetrations_over_2mm'] and not r['after_0_3s_penetrations_over_2mm'],r
 for r in [x for x in sync if x['scene']==sc]:assert r['source_sha256']==sha
page='''<!doctype html><meta charset="utf-8"><title>玩偶摆放与办公室地面更新</title><style>body{font:18px/1.7 system-ui;background:#edf1f4;color:#243646;max-width:1300px;margin:auto;padding:30px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0;background:white;padding:15px}img{width:100%}</style><h1>玩偶摆放与办公室地面更新</h1><p>H06 / H09 共用小狗沿朝向前移 4 厘米，最近凳沿余量约 1.6 厘米。H04 仍为小熊，改为直立，并添加小幅平底支撑，按床垫实际碰撞面放置。</p><p>办公室当前 Blender 源文件无地毯对象；已重新导出 MuJoCo / Isaac 并刷新白板前桌下的预览。</p><p>家庭与办公室共20个任务初始接触及0.3秒稳定性检查通过；H04/H06/H09另通过2秒静置检查。这不代表完成机器人抓取。</p><div class="grid">'''
for sc,t,label in [('reference_apartment','H04','H04：床上直立小熊'),('reference_apartment','H06','H06：小狗靠近凳沿'),('office','O06','O06：办公桌周围地面'),('office','O10','白板前桌下地面')]:
 page+=f'<figure><img src="../task40_layout_revision/{sc}_{t}/isaac.png"><figcaption>{label}</figcaption></figure>'
page+='</div><p><a href="validation.json">两秒静置检查</a> · <a href="../scenes_tasks_atlas/index.html">四场景与40任务汇总</a></p>';O.mkdir(exist_ok=True);(O/'index.html').write_text(page)
