"""Migrate reviewed office overrides after proving their target assets unchanged."""
from pathlib import Path
import argparse,hashlib,json,sys,xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--backup',type=Path,default=Path('/home/wbc/projects/humanoidbench_backups/o11_compact_matching_handles_20261121_before'))
parser.add_argument('--profile-suffix',default='compact_handles')
args=parser.parse_args();BACKUP=args.backup
TOOLS=Path('/home/wbc/BenchMark/robocasa-tools');CONFIGS=TOOLS/'configs'
sys.path[:0]=[str(ROOT),str(TOOLS)]
old=json.loads((BACKUP/'isaac_assets/office/authoring_manifest.json').read_text())
new=json.loads((ROOT/'isaac_assets/office/authoring_manifest.json').read_text())
sha=hashlib.sha256((ROOT/'source/blender_master/office.blend').read_bytes()).hexdigest()
assert new['source_sha256']==sha
def write(path,value):
    temp=path.with_name(path.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2));temp.replace(path)
def signature(c):return {k:v for k,v in c.items() if k!='name'}
def body(data,name):return next(b for b in data['bodies'] if b['id']==name)
targets={'O02':'O11','O05':'O08','O06':'S02','O08':'O09'}
proof={}
for task,name in targets.items():
    a,b=body(old,name),body(new,name)
    unchanged={k:a[k]==b[k] for k in ['world_matrix','parent','joints','inertial']}
    unchanged['collisions_ignoring_generated_name']=[signature(c) for c in a['collisions']]==[signature(c) for c in b['collisions']]
    assert all(unchanged.values()),(task,unchanged)
    proof[task]={'target_body':name,'unchanged_fields':unchanged}
oldmeta=json.loads((BACKUP/'scenes/office/task40_authoring.json').read_text())
newmeta=json.loads((ROOT/'scenes/office/task40_authoring.json').read_text())
assert all(oldmeta[k].get('O05')==newmeta[k].get('O05') for k in ['goals','robot_spawns','resets'])
overrides_path=CONFIGS/'humanoidbench_task_overrides.json';overrides=json.loads(overrides_path.read_text())
previous_file=overrides['office']['O06']['collision_profile_file']
profile=json.loads((CONFIGS/previous_file).read_text())
assert profile['source_sha256'] in [old['source_sha256'],sha]
xml=ET.parse(ROOT/'scenes/office/scene.xml').getroot();assets=xml.find('asset')
mesh_by_hash={}
for mesh in assets.findall('mesh'):
    if not mesh.get('file'):continue
    path=Path(mesh.get('file'))
    if not path.is_absolute():path=ROOT/'scenes/office'/path
    digest=hashlib.sha256(path.read_bytes()).hexdigest();mesh_by_hash.setdefault(digest,[]).append(mesh.get('name'))
mesh_map={}
for row in profile['source_meshes']:
    candidates=mesh_by_hash[row['sha256']];assert len(candidates)==1,candidates
    mesh_map[row['mesh']]=candidates[0];row['mesh']=candidates[0]
visual_map={k.replace('mesh','visual'):v.replace('mesh','visual') for k,v in mesh_map.items()}
for row in profile['parts']:row['source_visual']=visual_map[row['source_visual']]
for row in profile['components']:row['visual']=visual_map[row['visual']]
old_s02,new_s02=body(old,'S02'),body(new,'S02')
for i,name in enumerate(profile['remove_collision_geoms']):
    old_matches=[c for c in old_s02['collisions'] if c['name']==name]
    if not old_matches:
        assert name in {c['name'] for c in new_s02['collisions']};continue
    matches=[c for c in new_s02['collisions'] if signature(c)==signature(old_matches[0])]
    assert len(matches)==1;profile['remove_collision_geoms'][i]=matches[0]['name']
profile['source_sha256']=sha;profile['profile']='o06-s02-tight-grasp-surfaces-preserved-'+args.profile_suffix+'-20261121'
profile['source_migration']={'reason':'Office O11 handle/stapler revision only. Reviewed S02 physical attributes and actual visual mesh file hashes unchanged; original collision proxies matched by complete local attributes.','previous_source_sha256':old['source_sha256']}
filename='g1_o06_chair_collision_20261121_'+args.profile_suffix+'.json';write(CONFIGS/filename,profile)
for task in targets:
    row=overrides['office'][task];assert row['source_sha256'] in [old['source_sha256'],sha]
    row['source_sha256']=sha
    row.setdefault('source_migration',{}).update(compact_matching_handles_source_sha256=sha,target_physics_unchanged_compact_handles=True)
overrides['office']['O06']['collision_profile_file']=filename;write(overrides_path,overrides)
from humanoidbench.env import SceneEnv
from g1_humanoidbench_tasks import configure
for task in targets:
    with SceneEnv('office',robot=True,task=task) as e:
        configure(e);status=e.task['local_override_status'];assert status['status']=='applied',status
        proof[task]['runtime_status']=status
report={'status':'passed','source_sha256':sha,'before_source_sha256':old['source_sha256'],'overrides':proof,
        'o05_canonical_metadata':{k:newmeta[k]['O05'] for k in ['robot_spawns','goals']},
        'o06_collision_profile':{'file':str(CONFIGS/filename),'source_sha256':sha,'source_meshes':profile['source_meshes'],'source_migration':profile['source_migration']}}
write(ROOT/'artifacts/task_expansion_20261121/office_override_migration.json',report)
print(json.dumps({'status':'passed','source_sha256':sha,'overrides':list(targets),'o06_profile':filename}))
