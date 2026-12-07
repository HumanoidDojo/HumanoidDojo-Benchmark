from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parents[1];O=R/'artifacts/prone_puppy'
source=R/'source/blender_master/reference_apartment.blend';sha=hashlib.sha256(source.read_bytes()).hexdigest()
rows=[r for r in json.loads((R/'artifacts/task40_layout_revision/validation.json').read_text()) if r['scene']=='reference_apartment']
assert len(rows)==10 and all(r['source_sha256']==sha and not r['initial_penetrations_over_2mm'] and not r['after_0_3s_penetrations_over_2mm'] for r in rows)
sync=json.loads((O/'isaac_sync.json').read_text());assert sync['position_m']<1e-5
(O/'validation.json').write_text(json.dumps({'source_sha256':sha,'home_task_starts_checked':10,'tasks':[r for r in rows if r['task'] in ['H06','H09']],'isaac_sync':sync,'scope':'Initial state and 0.3 s settling; not actual grasp/lift success'},ensure_ascii=False,indent=2))
page='''<!doctype html><meta charset="utf-8"><title>H06 / H09 · 趴姿小狗</title><style>body{background:#edf1f4;color:#243646;font:18px/1.7 system-ui,sans-serif;max-width:1500px;margin:30px auto;padding:20px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:20px}figure{background:white;border-radius:12px;margin:0;padding:16px}img{width:100%;border-radius:8px}a{color:#156f9a}@media(max-width:750px){.grid{grid-template-columns:1fr}}</style><h1>H06 / H09 共用：细腰趴姿小狗</h1><p>Blender 连续曲面重塑肩背、四肢和口鼻，薄曲面垂耳、内嵌小眼睛、鼻孔与约 4.5 万根短绒几何。身体腰部收窄，保留轻微头部关节柔性；没有启用体积挤压软体。</p><p>碰撞外形约 36.7 × 20.4 × 20.3 cm，腰宽 9.4 cm，总质量 220 g，滑动摩擦系数 1.2。仍放在原矮凳上，H06 抱到床上，H09 与小玩偶一起收纳。</p><div class="grid"><figure><img src="isaac_three_quarter.png"><figcaption>Isaac RTX · 真实场景渲染</figcaption></figure><figure><img src="mujoco_three_quarter.png"><figcaption>MuJoCo · 同一 Blender 模型</figcaption></figure></div><h2>Blender 模型预览</h2><figure><img src="blender_sculpt.png"><figcaption>Blender Cycles 棚拍；与场景渲染照明不同</figcaption></figure><h2>任务视角</h2><div class="grid">'''
for t in ['H06','H09']:
 page+=f'<figure><img src="../task40_layout_revision/reference_apartment_{t}/isaac.png"><figcaption>{t} · 当前初始操作视角</figcaption></figure>'
page+='''</div><p>验证：家庭10个任务初始接触和0.3秒稳定性检查通过；合成放置检查显示小狗可放入现有收纳箱，没有超过2mm的碰撞穿透。上述检查不代表机器人已完成实际抓取。</p><p><a href="validation.json">仿真检查记录</a> · <a href="container_fit.json">收纳箱尺寸检查</a> · <a href="../scenes_tasks_atlas/index.html">四场景与40任务汇总</a></p>'''
(O/'index.html').write_text(page);print(O/'index.html')
