"""Join readiness, real WBC prerequisites and partial manipulation evidence."""
from pathlib import Path
import json,html,hashlib,datetime
R=Path(__file__).resolve().parents[1];out=R/'artifacts/task40_wbc_batch'
batch=json.loads((out/'results.json').read_text());audit=json.loads((R/'artifacts/task40_execution/results.json').read_text());tasks=json.loads((R/'tasks/catalog40.json').read_text())['tasks'];lift=json.loads((R/'artifacts/g1_box_lift_wbc/result.json').read_text());lookup={(r['scene'],r['id']):r for r in audit['results']}
rows=[]
for t in tasks:
 variants=[r for r in batch['results'] if r['id']==t['id']];cells=[]
 for r in variants:
  a=lookup[r['scene'],r['id']];cells.append(f"{html.escape(r['scene'])}：资产{'通过' if a['readiness_checks_passed'] else '失败'}；WBC {'通过' if r['balance_passed'] else '失败'}（{r.get('sim_seconds',0):.2f}s） <a href='{r['scene']}_{r['id']}.json'>记录</a> <a href='{r['scene']}_{r['id']}.npz'>轨迹</a>"+(f"<br>{html.escape(str(r['balance_failure']))}" if r.get('balance_failure') else ''))
 stages=' → '.join(t['stages']);partial=f"<br>I10 搬起片段本次重跑：{'通过' if lift['success'] else '失败'}；抬升 {lift['max_lift_m']*100:.1f}cm，保持 {lift['continuous_two_hand_hold_s']:.2f}s。预设可达初态；未放车和推行。" if t['id']=='I10' else ''
 rows.append(f"<tr><td>{t['id']}</td><td>{html.escape(t['instruction'])}</td><td>{'<br>'.join(cells)}</td><td>未执行完整任务{partial}</td><td>{html.escape(stages)}</td></tr>")
(out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>40任务全量检查与执行覆盖</title><style>body{margin:30px;background:#edf1f5;color:#183049;font:16px sans-serif;line-height:1.7}table{width:100%;border-collapse:collapse;background:white}td,th{border:1px solid #ccd7df;padding:12px;text-align:left;vertical-align:top}.banner{padding:20px;background:#fff0ce;border-radius:12px}a{color:#235aa0}code{background:white}img{max-width:800px;width:100%}</style><h1>40任务：本次全量测试结果</h1><div class="banner"><b>完整任务执行 0 / 40；完整任务未执行 40。</b><p>目前缺少40项任务的完整操作控制器与目标成功判定器。以下是已实际运行的资产检查、任务初态下的G1站立平衡，以及I10抱箱子任务；不是40项任务均已尝试或成功。</p></div>'''+f"<p>覆盖 {batch['variants_tested']} / 50 场景任务组合；家庭10项在两套住宅各测一次。资产检查通过 {audit['readiness_passed_variants']} / 50。WBC平衡通过 {batch['balance_passed']}，失败 {batch['balance_failed']}，每组目标8秒。</p>"+'''<p>平衡判定：MuJoCo状态有限、无求解器警告、骨盆高度不低于0.45m、躯干竖直分量不低于0.5。使用默认出生点与WBC初始化站姿，不代表机器人已到达目标物体，也没有测试持物行走或精细抓取。</p><p><a href="results.json">WBC全量数据</a> · <a href="../task40_execution/results.json">资产全量数据</a> · <a href="../g1_box_lift_wbc/index.html">I10搬起片段</a></p><table><tr><th>编号</th><th>任务</th><th>实际运行的前置检查</th><th>完整执行状态</th><th>仍需实现并验证的完整步骤</th></tr>'''+''.join(rows)+'''</table><p>复现：<code>.venv/bin/python tools/validate_task40_execution.py</code>；<code>.venv/bin/python tools/test_task40_wbc.py</code>；<code>.venv/bin/python tools/g1_box_lift.py --free-base</code>；<code>.venv/bin/python tools/report_task40_wbc.py</code>。</p></html>''')
assert len(batch['results'])==50 and len({(r['scene'],r['id']) for r in batch['results']})==50
assert len({r['id'] for r in batch['results']})==40
print({k:v for k,v in batch.items() if k!='results'})

manifest={'generated_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'simulation_only':True,'controller_sha256':hashlib.sha256((R/'humanoidbench/controllers/groot_wbc.py').read_bytes()).hexdigest(),'test_script_sha256':hashlib.sha256((R/'tools/test_task40_wbc.py').read_bytes()).hexdigest(),'weights':json.loads((R/'models/groot_wbc/provenance.json').read_text()),'partial_lift_summary':{k:v for k,v in lift.items() if k!='rows'},'full_task_status':'NOT_EXECUTED: complete task controllers absent'}
(out/'provenance.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
