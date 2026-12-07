"""Publish evidence for complete-scene contacts and task-region physics."""
import json,html,hashlib
from pathlib import Path
R=Path(__file__).resolve().parents[1];O=R/'artifacts/operation_region_audit'
rows=json.loads((O/'validation.json').read_text());fixed=json.loads((O/'fixed_intersections.json').read_text())
assert len(rows)==40
for row in rows:
 assert row['source_sha256']==hashlib.sha256((R/'source/blender_master'/f'{row["scene"]}.blend').read_bytes()).hexdigest()
 assert not row['full_scene_initial_penetrations_over_2mm']
 assert not row['region_initial_penetrations_over_2mm']
 assert not row['region_after_0_3s_penetrations_over_2mm']
 assert row['physics']['passed'] and row['mass_friction_checks_passed']
assert all(not x['cross_object_penetrations_over_2mm'] for x in fixed)
page='''<!doctype html><meta charset="utf-8"><title>四场景物理与穿透检查</title><style>body{font:17px/1.65 system-ui,sans-serif;background:#eef2f5;color:#193348;max-width:1300px;margin:32px auto;padding:20px}table{width:100%;border-collapse:collapse;background:white}td,th{padding:10px;border-bottom:1px solid #d8e0e6;text-align:left}details{max-width:650px}a{color:#176593}small{color:#576778}</style><h1>四场景 × 40任务：操作区域物理检查</h1><p>先检查完整物理场景，再检查按任务筛选的模型。40 个任务初态和 0.3 秒稳定性检查均未发现超过 2 mm 的物体穿透；质量、摩擦和可操作关节检查通过。</p><p>操作区覆盖目标与目的地周围 60 cm、所属整组支撑家具和推车通道。区域内全部可动物体保留物理，区域外只显示；固定结构继续提供碰撞支撑。</p><p>已修正：办公室柜子嵌墙、遗漏的小地毯；零售地砖与家具底部重叠、侧柜与邻柜重叠；G1 初始化按实际地板高度落脚。</p><p><small>检查使用仿真碰撞形状，容差 2 mm；同一家具内部装配以及工厂墙体/门框的固定搭接单列，不作为物品穿模。此报告不代表40个完整操作任务已成功，也不保证任意后续遥操作轨迹没有穿透。性能数据为CPU物理和电机PD，未包含DDS与渲染负载。</small></p><p><a href="validation.json">40任务详细记录</a> · <a href="fixed_intersections.json">固定物体距离检查</a> · <a href="../scenes_tasks_atlas/index.html">最新场景与任务图</a></p><table><tr><th>场景 / 任务</th><th>物理机制数</th><th>仅显示</th><th>物理耗时 / 20ms</th><th>操作区</th></tr>'''
for r in rows:
 p=r['physics_profile'];anchors=[x['anchor'] for x in p['operation_regions']]
 page+=f'<tr><td>{html.escape(r["scene"])} / {r["task"]}</td><td>{len(p["active_props"])}</td><td>{len(p["visual_only_props"])}</td><td>{r["physics"]["mean_cycle_ms"]:.2f} ms</td><td><details><summary>{len(anchors)} 个区域锚点</summary>{html.escape(", ".join(anchors))}<br>保留物理：{html.escape(", ".join(p["active_props"]))}</details></td></tr>'
page+='</table>'
(O/'index.html').write_text(page)
print(O/'index.html')
