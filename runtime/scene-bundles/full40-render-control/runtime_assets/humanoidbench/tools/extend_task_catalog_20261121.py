"""Versioned task/rubric/quality expansion for the 2026-11-21 authored assets."""
from pathlib import Path
import copy, hashlib, json, sys
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
BENCH=Path('/home/wbc/BenchMark/robocasa-tools')
CONFIG=BENCH/'configs'

def read(p): return json.loads(p.read_text())
def write(p,d): p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def phase(name,completion,failure,d=1,k=2):
 return dict(name=name,completion=completion,failure=failure,d=d,k=k,importanceReason=completion)

new=[]
def task(id,scene,instruction,objects,phases,terminal,**extra):
 row=dict(id=id,domain={'office':'办公','retail':'零售','factory':'工业'}[scene],difficulty='中',category='long_horizon_or_wholebody',instruction=instruction,objects=objects,stages=[p['name'] for p in phases],scenes=[scene],constraints=[],terminal_description=terminal,failure_description='未完成全部必需阶段、放错目标或未满足真实接触和稳定条件时不成功；跌倒、目标丢失和越界沿用现有终止规则。',scoring_condition_version=('factory-wide-flat-real-parts-20261121-v1' if scene=='factory' else 'task-expansion-20261121'),scoring_phase_descriptions={f'{id}-{i:02d}':p for i,p in enumerate(phases,1)},**extra)
 new.append(row)

task('O11','office','打开左侧靠墙木质打印机桌柜的右抽屉，拿出大号订书机',['O_desk_right_drawer','O_stapler'],[
 phase('拉开右侧抽屉','真实手部或把手接触，抽屉沿滑轨拉出至少24厘米。','抽屉未打开足够距离，或缺少手部操作记录。',2,2),
 phase('抓取并完全取出订书机','开抽屉后抓起指定订书机，离开支撑并完全退出抽屉内腔。','取错对象、仍由抽屉承重或未完整取出。',2,2),
 phase('在抽屉外持稳','订书机完整处于抽屉内腔外，保持真实手部控制、无环境承重，线速度≤0.08m/s、角速度≤0.25rad/s连续1秒。','未完整取出、松手掉落或未持稳1秒。',1,3)],
 '右侧抽屉已拉出至少24厘米；大号订书机完全取出且由手持稳1秒，无环境承重。')
task('R11','retail','拿起收银台上的扫码枪，扫描箱子顶部条形码',['R_scanner','R_barcode_box'],[
 phase('拿起扫码枪','真实手部抓持扫码枪并离开台面至少4厘米，无环境承重。','未抓持扫码枪，或仍由台面承重。',1,2),
 phase('对准顶部条形码','拿起后光轴射入正确条形码标签内部，距离4–45厘米、入射角≤45度且无遮挡。','对错箱、背面、超距、偏离标签或存在遮挡。',2,2),
 phase('完成有效扫码','保持手持、无环境承重及有效光轴条件，连续0.5秒读取HB-R11-20261121；成功读码事件在本回合锁存。','仅碰箱、靠近、闪过、遮挡或未连续有效读取0.5秒均不算完成。',2,3)],
 '拿起扫码枪后有效光轴无遮挡命中箱顶条形码并连续读取0.5秒，产生本回合的正确读码事件。')
for offset,(i,name,count) in enumerate([(4,'带毂链轮',12),(5,'多孔气动歧管',6),(6,'桥形安装架',6)],11):
 id=f'I{offset:02d}';src=f'F31_part_{i}_0';dest='F32_bin'
 task(id,'factory',f'从面对靠右墙零件桌时左侧的{name}宽浅料盒中取出一个平放零件，放入旁边唯一小推车上的接收盒',[src,dest,f'F31_bin_{i}','F32_cart'],[
  phase(f'从{name}盒取件',f'从料盒内{count}个平放的{name}中任选一个，真实手部抓持、完整离开源盒内腔且无环境承重。','取错类型或未离开源盒支撑。'),
  phase('搬到小车接收盒','持有所选同类零件并到达唯一小推车的共用接收盒上方。','到达其他料盒或持件失控。'),
  phase('入盒松手并放稳','所选零件完整进入指定目标盒，获得盒底支撑、松手且满足速度阈值连续1秒。','错盒、挂沿、仍持件、未放稳或之后掉出。',1,3)],
  f'所选{name}完整位于唯一小推车的共用接收盒内，盒底真实支撑、已松手并稳定1秒；每回合所选零件锁定，不可混用多个零件阶段成绩。',scoring_candidates=[f'F31_part_{i}_{j}' for j in range(count)])

p=ROOT/'tasks/catalog40.json';catalog=read(p);catalog['tasks']=[t for t in catalog['tasks'] if t['id'] not in ({x['id'] for x in new}|{'I14','I15','I16'})]+new
catalog['count']=catalog['variants']=len(catalog['tasks']);catalog['revision']='2026-11-21-wide-flat-real-parts';write(p,catalog)
base=CONFIG/'g1_task_scoring_rubric_20261114_o07_single_hand.json';rubric=read(base)
rubric['version']='2026-11-21-wide-flat-parts-v1';rubric['description']='四场景45任务、146评分细分阶段；新增O11、R11、I11–I13，办公室任务移至左墙木质打印机桌柜原右抽屉；工厂左侧三项采用IPD真实工业CAD链轮/气动歧管/桥形安装架，宽浅箱内零件单层平躺并可任选同类1件，使用唯一小推车的一个共用接收盒；旧40任务阶段与权重保留。'
rubric['parent_rubric_sha256']=hashlib.sha256(base.read_bytes()).hexdigest()
for row in new:
 phases=list(copy.deepcopy(row['scoring_phase_descriptions']).values());total=sum(p['d']*p['k'] for p in phases)
 for i,p in enumerate(phases,1):
  weight=p['d']*p['k']/total;p.update(id=f"{row['id']}-{i:02d}",weight=weight,max=100*weight,displayMax=round(100*weight,1))
 rubric['tasks'].append(dict(id=row['id'],domain=row['domain'],difficulty=row['difficulty'],name=row['instruction'],terminal=row['terminal_description'],reason='新增可抓取资产与物理事件判定',baseTotal=total,phases=phases,imageBase=f"{row['scenes'][0]}_{row['id']}",orderNote='阶段依赖由只读物理观察器验证',sourceNote='2026-11-21 Blender authored expansion',objects=row['objects'],constraints=row['constraints']))
rubric['difficultyCounts']=dict(Counter(t['difficulty'] for t in rubric['tasks']))
rubric_path=CONFIG/'g1_task_scoring_rubric_20261121_wide_flat_parts.json';write(rubric_path,rubric)
thresholds=read(CONFIG/'g1_task_scoring_thresholds_20261121_deep_bins.json');thresholds.update(version='g1-task-scoring-thresholds-20261121-wide-flat-parts',rubric_version=rubric['version']);write(CONFIG/'g1_task_scoring_thresholds_20261121_wide_flat_parts.json',thresholds)
hash=hashlib.sha256(rubric_path.read_bytes()).hexdigest()
p=BENCH/'g1_task_scoring.py';s=p.read_text();import re
s=re.sub(r"RUBRIC_PATH = CONFIG_DIR / '[^']+'",f"RUBRIC_PATH = CONFIG_DIR / '{rubric_path.name}'",s)
s=re.sub(r"THRESHOLDS_PATH = CONFIG_DIR / '[^']+'","THRESHOLDS_PATH = CONFIG_DIR / 'g1_task_scoring_thresholds_20261121_wide_flat_parts.json'",s)
s=re.sub(r"SOURCE_RUBRIC_SHA256 = '[^']+'",f"SOURCE_RUBRIC_SHA256 = '{hash}'",s);p.write_text(s)
# Generate fixed task/phase bindings from the same executable observer mapping.
sys.path[:0]=[str(BENCH),str(ROOT)]
from g1_scoring_observer import task_rules
bindings=read(CONFIG/'g1_motion_quality_tasks_20261114_o07_single_hand.json')
profiles=read(CONFIG/'g1_motion_quality_regrasp.json')
for row in new:
 id=row['id'];placeholder=[f'object:{i}' for i in range(len(row['objects']))];rules=task_rules(id,placeholder);out=[];pp={}
 for i,rule in enumerate(rules,1):
  template=copy.deepcopy(bindings['tasks']['I01']['phases'][min(i-1,2)])
  pid=f'{id}-{i:02d}';kind=rule['kind'];idx=int(rule['object'].split(':')[1]);dest=rule.get('destination')
  template.update(phase_id=pid,phase_name=row['stages'][i-1],kind=kind,rule=rule,controlled_object_index=idx,destination_object_index=int(dest.split(':')[1]) if dest else None,hand_requirement='any',pure_hold_verification=kind=='hold',task_frame='destination' if dest else 'world',maintain_contact=kind!='place')
  out.append(template)
  pp[pid]=copy.deepcopy(profiles['task_phase_profiles']['I01'][f'I01-{min(i,3):02d}']);pp[pid].update(kind=kind,motion_expected=kind not in ('hold','scan_read'))
 bindings['tasks'][id]=dict(task_id=id,parallel_object_phases=[],phases=out)
 profiles['task_phase_profiles'][id]=pp
bindings.update(revision='2026-11-21-wide-flat-real-parts',rubric_sha256=hash,phase_count=sum(len(t['phases']) for t in bindings['tasks'].values()))
profiles['version']='2026-11-21-wide-flat-real-parts';write(CONFIG/'g1_motion_quality_tasks_20261121_wide_flat_parts.json',bindings);write(CONFIG/'g1_motion_quality_20261121_wide_flat_parts.json',profiles)
for name,old,newpath in [('g1_motion_quality_observer.py','g1_motion_quality_tasks_20261114_o07_single_hand.json','g1_motion_quality_tasks_20261121_wide_flat_parts.json'),('g1_motion_quality.py','g1_motion_quality_regrasp.json','g1_motion_quality_20261121_wide_flat_parts.json')]:
 p=BENCH/name;s=p.read_text();s=re.sub(r'g1_motion_quality(?:_tasks)?_(?:20261114_o07_single_hand|regrasp|20261121_left_parts|20261121_deep_bins|20261121_wide_flat_parts)\.json',newpath,s);p.write_text(s)
spatial=read(CONFIG/'g1_spatial_randomization.json')
for retired in ('I14','I15','I16'):spatial['tasks'].pop(retired,None)
for row in new:spatial['tasks'][row['id']]=dict(scene=row['scenes'][0],classification='fixed_station',groups=[],description='零件源盒、滑轨与条码光学使用同源固定工位；机器人沿用有界空间随机化。')
spatial['revision']='2026-11-21-wide-flat-real-parts';write(CONFIG/'g1_spatial_randomization.json',spatial)
print('Catalog',len(catalog['tasks']),'phases',bindings['phase_count'],'rubric',hash)

# Human-facing aliases track the current frozen revision; older named revisions remain available.
import shutil
for current, alias in [('g1_task_scoring_rubric_20261121_wide_flat_parts.json','g1_task_scoring_rubric.json'),('g1_motion_quality_tasks_20261121_wide_flat_parts.json','g1_motion_quality_tasks.json'),('g1_motion_quality_20261121_wide_flat_parts.json','g1_motion_quality.json'),('g1_task_scoring_thresholds_20261121_wide_flat_parts.json','g1_task_scoring_thresholds.json')]:
 if (CONFIG/current).exists():shutil.copy2(CONFIG/current,CONFIG/alias)

for scene in ['office','retail','factory']:
 p=ROOT/'scenes'/scene/'task_design.json';d=read(p);d['tasks']=[t for t in catalog['tasks'] if scene in t['scenes']];d['revision']=catalog['revision'];write(p,d)
