"""Audit every task with explicit execution gates; never promote resets to success.
Runs environment-only settling separately from robot model readiness.
Missing controllers are NOT_EXECUTED, not failed attempts or successful tasks.
"""
from pathlib import Path
import sys,json,hashlib,time,html
import numpy as np,mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
from humanoidbench.tasks import catalog,spec
OUT=R/'artifacts/task40_execution';OUT.mkdir(parents=True,exist_ok=True)
need={
'H01':['双臂抱持','无夹具站立保持'], 'H02':['碗抓取','移动至水池','释放落入水池'],
'H03':['瓶身抓取','扶正并稳定释放'], 'H04':['床上抓取','搬运放置'],
'H05':['水杯抓取','持物行走','桌面释放'], 'H06':['蹲起平衡','地面抓取','沙发放置'],
'H07':['弯腰平衡','抓门把','接触开门'], 'H08':['开冰箱','取苹果','水池放置'],
'H09':['大小玩偶分别抓取','容器装载','双臂抱箱','桌面释放'],
'H10':['单手持瓶','脚踏动作和平衡','桶盖联动操作','投放和复位'],
'O01':['胶带卷抓取','入筐释放'], 'O02':['马克笔实际抓握','离桌至少3厘米且无外物支撑','持续抓握保持0.5秒'],
'O03':['白板擦抓取','靠板释放','磁吸保持'], 'O04':['倾斜文件盒取出','桌面释放'],
'O05':['双臂抱篮','持物搬运','柜旁放置'], 'O06':['椅子接触推行','行走平衡','目标位置停止'],
'O07':['接触开柜','单手竖取文件盒'], 'O08':['蹲起平衡','地面靠垫抓取','椅上释放'],
'O09':['接触开柜','单手竖取','持物行走','远桌释放'], 'O10':['白板擦抓取','维持板面接触','覆盖擦除轨迹'],
'R01':['商品抓取','入篮释放'], 'R02':['货架取瓶','入篮释放'], 'R03':['提手抓握','无夹具稳定提篮'],
'R04':['货架抓取','持物行走','柜台放置'], 'R05':['柜台抓瓶','跨排导航和持物行走','货架放置'],
'R06':['蹲起平衡','地面商品抓取','货架放置'], 'R07':['冰柜开门','瓶子抓取','柜台放置'],
'R08':['弯腰平衡','提手抓握','地面提篮'], 'R09':['地面提篮','持物行走','柜台放置'],
'R10':['推把接触控制装载两盒的购物车直线前进1.5米','车轮接地、车内两盒不掉落','到收银台停靠区后连续停稳1秒','逐件取出不同盒，前件释放稳定后才操作后件','两盒最终同时由指定收银台实际台面支撑并稳定释放'],
'I01':['粗管抓取','入筐释放'], 'I02':['细管抓取','入筐释放'], 'I03':['异形零件抓取','入筐释放'],
'I04':['货架双臂取箱','持物行走','传送带放置'], 'I05':['传送带取箱','持物行走','货架放置'],
'I06':['接触开门','机器人穿过门洞'], 'I07':['弯腰双臂抱箱','持物站起','货架放置'],
'I08':['抓推把','与小车协同行走','目标位置停止'], 'I09':['三件零件分别入筐','双臂抱筐','双层车上层放置','抓推把和推行'],
'I10':['无夹具双臂抱箱','小车放置释放','抓推把和推行','目标位置停止']}
results=[];started=time.time()
for scene in SCENES:
 tasks=[t for t in catalog() if scene in t['scenes']]
 with SceneEnv(scene,robot=True) as robot,SceneEnv(scene) as passive:
  for task in tasks:
   row={'id':task['id'],'scene':scene,'instruction':task['instruction'],'required_stages':task['stages'],'missing_execution_capabilities':need[task['id']],'execution_status':'NOT_EXECUTED','task_success':None,'controller':None,'attempt_count':0,'robot_rollout':None,'reason':'未接入覆盖完整任务的控制器及成功判定器；没有以零动作步进代替任务执行。','asset_errors':[],'warnings':[]}
   try:
    resolved=spec(scene,task['id']);robot.task=resolved;robot.reset();m,d=robot.model,robot.data
    row['source_sha256']=resolved['source_sha256'];row['source_matches']=hashlib.sha256((R/'source/blender_master'/f'{scene}.blend').read_bytes()).hexdigest()==resolved['source_sha256']
    if not row['source_matches']:row['asset_errors'].append('Blender 源文件与导出版本不一致')
    row['objects']=resolved['objects'];missing=[n for n in resolved['objects'] if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)<0]
    if missing:row['asset_errors'].append('缺失资产: '+', '.join(missing))
    row['actuators']=m.nu;row['dex3_per_hand']={s:sum(f'{s}_hand_' in m.actuator(a).name for a in range(m.nu)) for s in ['left','right']}
    if m.nu!=43 or any(n!=7 for n in row['dex3_per_hand'].values()):row['asset_errors'].append('机器人执行器不匹配')
    if not np.isfinite(d.qpos).all():row['asset_errors'].append('初态非有限值')
    # Only environment passive settling here: NO robot task execution.
    passive.task=resolved;passive.reset();pm,pd=passive.model,passive.data
    before={n:pd.xpos[pm.body(n).id].copy() for n in resolved['objects'] if mujoco.mj_name2id(pm,mujoco.mjtObj.mjOBJ_BODY,n)>=0}
    for _ in range(250):passive.step()
    mujoco.mj_forward(pm,pd)
    row['passive_settling']={'seconds':float(pd.time),'robot_present':False,'finite':bool(np.isfinite(pd.qpos).all()),'solver_warnings':{str(i):int(w.number) for i,w in enumerate(pd.warning) if w.number},'objects':[]}
    for n,pos in before.items():
     b=pm.body(n).id;shift=float(np.linalg.norm(pd.xpos[b]-pos));rec={'body':n,'displacement_m':shift,'initial_origin':pos.tolist(),'final_origin':pd.xpos[b].tolist()};row['passive_settling']['objects'].append(rec)
     if shift>.15:row['warnings'].append(f'{n} 在无机器人静置 0.5 秒中移动 {shift:.3f} m，需检查初态或支撑')
    if not row['passive_settling']['finite'] or row['passive_settling']['solver_warnings']:row['asset_errors'].append('无机器人静置出现数值异常')
    row['readiness_checks_passed']=not row['asset_errors']
   except Exception as exc:row['asset_errors'].append(str(exc));row['readiness_checks_passed']=False
   row['existing_partial_evidence']=None
   if task['id']=='I10':
    r=json.loads((R/'artifacts/g1_box_lift_wbc/result.json').read_text());prov=json.loads((R/'artifacts/g1_box_lift_wbc/provenance.json').read_text());current=hashlib.sha256((R/'scenes/factory/scene_g1.xml').read_bytes()).hexdigest()==prov['source_model_sha256']
    row['existing_partial_evidence']={'kind':'自由基座搬起子任务；本次审计未重跑','file':'../g1_box_lift_wbc/index.html','source_model_matches':current,'lift_success':r['success'],'max_lift_m':r['max_lift_m'],'hold_s':r['continuous_two_hand_hold_s'],'full_task_success':False,'changed_initial_arrangement':True}
   results.append(row);(OUT/f'{scene}_{task["id"]}.json').write_text(json.dumps(row,ensure_ascii=False,indent=2));print(scene,task['id'],'readiness',row['readiness_checks_passed'],'warnings',len(row['warnings']),'NOT_EXECUTED',flush=True)
summary={'logical_tasks':40,'scene_task_variants':len(results),'full_task_passed':0,'full_task_failed':0,'full_task_not_executed':40,'readiness_passed_variants':sum(r['readiness_checks_passed'] for r in results),'variants_with_warnings':sum(bool(r['warnings']) for r in results),'elapsed_seconds':time.time()-started,'results':results,'note':'本报告覆盖基础检查与执行前置条件，不宣称已执行40个完整任务。'}
(OUT/'results.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
rows=[]
for t in catalog():
 rr=[r for r in results if r['id']==t['id']];checks='<br>'.join(f'{html.escape(SCENES[r["scene"]])}：'+('基础检查通过' if r['readiness_checks_passed'] else '基础检查异常')+f'，{len(r["warnings"])} 项提示 <a href="{r["scene"]}_{t["id"]}.json">记录</a>' for r in rr)
 warnings='<br>'.join(html.escape(w) for r in rr for w in r['asset_errors']+r['warnings']);evidence='<a href="../g1_box_lift_wbc/index.html">自由基座搬起子任务记录；完整 I10 未执行</a>' if t['id']=='I10' else '无完整机器人执行证据'
 rows.append(f'<tr><td>{t["id"]}</td><td>{t["domain"]} / {t["difficulty"]}</td><td>{html.escape(t["instruction"])}</td><td>{checks}<small>{warnings}</small></td><td>未执行<br>{evidence}</td><td>{"；".join(need[t["id"]])}<details><summary>要求的动作顺序</summary>{" → ".join(t["stages"])}</details></td></tr>')
(OUT/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>40 任务验证覆盖与执行缺口</title><style>body{margin:28px;background:#edf1f5;color:#183049;font:16px "Noto Sans CJK SC",sans-serif;line-height:1.7}table{border-collapse:collapse;background:white;width:100%}td,th{border:1px solid #ccd7df;padding:12px;text-align:left;vertical-align:top}small{display:block;color:#9a4e10}a{color:#235aa0}.banner{background:#fff0ce;padding:20px;border-radius:12px}code{font-size:14px}</style><h1>40 个任务：基础验证与执行缺口</h1><div class="banner"><b>完整任务通过 0 / 40；完整任务失败 0；未执行 40。</b><p>本程序仅运行前置检查，不调用操作控制器；这里的未执行仅指本程序。真实操作尝试和视频见 <a href="../task40_manipulation/index.html">操作实测报告</a>。加载、静置和关节编辑不算任务执行。已加入 GR00T WBC；I10 有自由基座搬起子任务证据，不计入完整通过数。</p></div><p>基础检查：50 个场景任务组合；包括两套住宅各10个家庭任务。检查资产、源文件一致性、G1及双侧Dex3执行器、任务初态，以及不含机器人的0.5秒静置。静置位移提示需要人工核对，不能直接认定任务失败。</p><p><a href="results.json">全部机器可读报告</a> · <a href="../g1_box_lift_wbc/index.html">自由基座搬起子任务</a> · <a href="../dual_engine/index.html">双引擎预览</a></p><table><tr><th>编号</th><th>分类</th><th>任务</th><th>基础检查</th><th>完整执行</th><th>缺失的执行能力</th></tr>'''+''.join(rows)+'</table><p>重新检查：<code>.venv/bin/python tools/validate_task40_execution.py</code>。必须先接入对应控制器、目标区域/完成条件和完整轨迹评价，才能将未执行改为通过或失败。</p></html>',encoding='utf8')
print(json.dumps({k:v for k,v in summary.items() if k!='results'},ensure_ascii=False),flush=True)
