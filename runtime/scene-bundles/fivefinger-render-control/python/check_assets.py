import sys,json,hashlib
from pathlib import Path
sys.path[:0]=['/opt/control']
from pxr import Usd,UsdUtils
B=Path('/bundle');O=Path('/output');root=B/'Right80_Portable/Open_MovingCamera.usdc'
layers,assets,missing=UsdUtils.ComputeAllDependencies(str(root))
report=dict(layer_count=len(layers),asset_count=len(assets),missing=list(map(str,missing)),files=[])
for p in [Path(x.realPath) for x in layers]+[Path(x) for x in assets]:
 if not p.is_file() or not p.resolve().is_relative_to(B):raise ValueError('Nonportable USD dependency '+str(p))
 report['files'].append(dict(path=str(p.relative_to(B)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
if missing:raise ValueError('Missing USD dependencies '+str(missing))
stage=Usd.Stage.Open(str(root));report['prim_count']=sum(1 for x in stage.Traverse());report['status']='passed'
(O/'usd-dependencies.json').write_text(json.dumps(report,indent=2));print('USD',report['layer_count'],report['asset_count'],report['prim_count'])
