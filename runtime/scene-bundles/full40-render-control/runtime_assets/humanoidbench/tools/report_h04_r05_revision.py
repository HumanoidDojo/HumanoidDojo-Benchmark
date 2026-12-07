import json,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/h04_r05_revision';records=json.loads((R/'artifacts/task40_layout_revision/validation.json').read_text());sync=json.loads((R/'artifacts/task40_layout_revision/isaac_validation.json').read_text())
for sc in ['reference_apartment','retail']:
 sha=hashlib.sha256((R/'source/blender_master'/f'{sc}.blend').read_bytes()).hexdigest()
 for row in [r for r in records if r['scene']==sc]:assert row['source_sha256']==sha and not row['initial_penetrations_over_2mm'] and not row['after_0_3s_penetrations_over_2mm'],row
 for row in [r for r in sync if r['scene']==sc]:assert row['source_sha256']==sha
page='''<!doctype html><meta charset="utf-8"><title>H04 比例与 R05 货柜调整</title><style>body{font:18px/1.7 system-ui;background:#edf1f4;color:#243646;max-width:1400px;margin:auto;padding:30px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0;padding:16px;background:white}img{width:100%}</style><h1>H04 小熊正常比例 · R05 货柜降低 5 厘米</h1><p>H04 撤销头缩小25%、身体放大25%的比例修改，保留小号尺寸和直立放置。R05 身后目标货柜缩短底部高度，层板和货品下降5厘米，底座仍贴地；放置目标高度由72厘米改为67厘米。</p><div class="grid">'''
for sc,tid,label in [('reference_apartment','H04','H04 正常头身比例、直立小熊'),('retail','R05','R05 身后货柜与预留位置')]:
 for engine in ['isaac','mujoco']:page+=f'<figure><img src="../task40_layout_revision/{sc}_{tid}/{engine}.png"><figcaption>{label} · {engine}</figcaption></figure>'
page+='</div><p>家庭与零售20个任务初态及0.3秒稳定性检查通过；未进行完整机器人操作测试。</p><a href="../scenes_tasks_atlas/index.html">四场景40任务汇总</a>'; (O/'index.html').write_text(page)
