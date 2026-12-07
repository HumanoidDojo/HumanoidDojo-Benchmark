import sys,json,hashlib,xml.etree.ElementTree as ET
from pathlib import Path
sys.path.insert(0,'/opt/control')
from pxr import Usd,UsdUtils
import mujoco
B=Path(__file__).resolve().parents[1];O=Path('/output');mapping=json.loads((B/'task-numbering.json').read_text())['public_to_runtime']
folders={'H':'公寓_IsaacSim_USD','O':'办公室_IsaacSim_USD','R':'超市_IsaacSim_USD'}
rows=[];allfiles=set();errors=[]
for public,native in sorted(mapping.items()):
 path=(B/'figure_dojo/_fixed_render/task_entries/factory'/f'{native}_replay.usda' if native[0]=='I' else B/'figure_dojo'/folders[native[0]]/'benchmark_replays'/f'{native}_replay.usda')
 try:
  layers,assets,missing=UsdUtils.ComputeAllDependencies(str(path));files=[Path(l.realPath) for l in layers]+[Path(x) for x in assets]
  invalid=[str(p) for p in files if not p.is_file() or not p.resolve().is_relative_to(B)]
  if missing or invalid:raise ValueError(json.dumps(dict(missing=list(map(str,missing)),invalid=invalid),ensure_ascii=False))
  stage=Usd.Stage.Open(str(path));count=sum(1 for p in stage.Traverse());allfiles.update(str(p.relative_to(B)) for p in files)
  rows.append(dict(public_task=public,runtime_task=native,status='passed',layers=len(layers),assets=len(assets),prims=count,files=sorted(str(p.relative_to(B)) for p in files)));stage=None
 except Exception as exc:errors.append(dict(task=public,error=str(exc)))
xml=[]
for scene in ['reference_apartment','office','retail','factory']:
 p=B/'runtime_assets/humanoidbench/scenes'/scene/'scene_g1.xml'
 try:
  model=mujoco.MjModel.from_xml_path(str(p));xml.append(dict(scene=scene,status='passed',nq=model.nq,nv=model.nv,nu=model.nu))
 except Exception as exc:errors.append(dict(scene=scene,error=str(exc)));xml.append(dict(scene=scene,status='failed'))
result=dict(status='failed' if errors else 'passed',tasks=rows,usd_unique_files=len(allfiles),xml=xml,errors=errors)
(O/'assets-results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(dict(tasks=len(rows),unique_files=len(allfiles),errors=errors),ensure_ascii=False));sys.exit(bool(errors))
