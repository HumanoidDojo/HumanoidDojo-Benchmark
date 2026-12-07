from pathlib import Path
import sys,json,time
R=Path(__file__).resolve().parents[2];W=R/'work/mujoco_rebuild';O=R/'outputs/g1_dex3_indoor';sys.path.insert(0,str(W/'runtime'))
import mujoco as mj,numpy as np
from PIL import Image
def name(m,t,i):return mj.mj_id2name(m,t,int(i))
def contacts(m,d,subset=None):
 out={}
 for c in d.contact:
  if c.dist>=-.002:continue
  g1,g2=map(int,c.geom);b1,b2=int(m.geom_bodyid[g1]),int(m.geom_bodyid[g2])
  if subset is not None and not ((b1 in subset) != (b2 in subset)):continue
  pair=tuple(sorted([name(m,mj.mjtObj.mjOBJ_GEOM,g1) or str(g1),name(m,mj.mjtObj.mjOBJ_GEOM,g2) or str(g2)]))
  out[pair]=max(out.get(pair,0),float(-c.dist))
 return [dict(geoms=list(k),depth_m=round(v,6)) for k,v in out.items()]
report=json.loads((O/'reports/validation.json').read_text(encoding='utf8')) if (O/'reports/validation.json').exists() else {}
for key in (sys.argv[1:] or ['office','retail','factory','reference_apartment','three_bedroom_v10']):
 p=O/'scenes'/key;m=mj.MjModel.from_xml_path(str(p/'scene.xml'));d=mj.MjData(m);mj.mj_forward(m,d)
 print('LOADED',key,m.ngeom,flush=True)
 rep={'mujoco_version':mj.__version__,'nbody':m.nbody,'ngeom':m.ngeom,'njnt':m.njnt,'initial_penetrations_gt_2mm':contacts(m,d),'joint_sweep':[]}
 catalog=json.loads((p/'interaction_catalog.json').read_text(encoding='utf8'))
 for ob in catalog['openable']:
  jid=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,ob['joint'])
  if jid<0:raise ValueError(ob)
  rootb=int(m.jnt_bodyid[jid]);sub={rootb}
  for b in range(rootb+1,m.nbody):
   if int(m.body_parentid[b]) in sub:sub.add(b)
  issues=[]
  for fraction in np.linspace(0,1,21):
   mj.mj_resetData(m,d)
   if 'fridge_drawer' in ob['joint']:
    for door in ['kitchen_fridge_door_0_joint','kitchen_fridge_door_1_joint']:
     dj=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,door)
     if dj>=0:d.qpos[m.jnt_qposadr[dj]]=m.jnt_range[dj,1]
   for prereq in ob.get('prerequisites',[]):
    dj=mj.mj_name2id(m,mj.mjtObj.mjOBJ_JOINT,prereq['joint'])
    if dj>=0 and prereq['position']=='fully_open':d.qpos[m.jnt_qposadr[dj]]=m.jnt_range[dj,1]
   d.qpos[m.jnt_qposadr[jid]]=m.jnt_range[jid,0]+fraction*(m.jnt_range[jid,1]-m.jnt_range[jid,0]);mj.mj_forward(m,d)
   c=contacts(m,d,sub)
   if c:issues.append({'fraction':fraction,'contacts':c})
  rep['joint_sweep'].append({'joint':ob['joint'],'samples':21,'preconditions':ob.get('prerequisites',[]) or ('Both refrigerator doors open' if 'fridge_drawer' in ob['joint'] else []),'issues':issues})
  if issues:print('SWEEP_ISSUE',key,ob['joint'],json.dumps(issues),flush=True)
 mj.mj_resetData(m,d);mj.mj_forward(m,d);q0=d.qpos.copy();t=time.time()
 for _ in range(5000):mj.mj_step(m,d)
 rep['settling_10s']={'finite':bool(np.all(np.isfinite(d.qpos))),'max_abs_qvel':float(np.max(np.abs(d.qvel))),'warnings':[{'index':i,'number':int(w.number)} for i,w in enumerate(d.warning) if w.number],'wall_time_s':round(time.time()-t,2),'final_penetrations_gt_2mm':contacts(m,d)}
 rep['settling_10s']['moving_dofs']=[{'dof':int(i),'joint':name(m,mj.mjtObj.mjOBJ_JOINT,m.dof_jntid[i]),'velocity':float(d.qvel[i])} for i in np.flatnonzero(np.abs(d.qvel)>.05)]
 mj.mj_resetData(m,d);mj.mj_forward(m,d)
 m.vis.global_.offwidth=2000;m.vis.global_.offheight=2000
 opt=mj.MjvOption();opt.geomgroup[:]=1;opt.geomgroup[2]=0;opt.geomgroup[5]=0;opt.sitegroup[:]=0
 size=(json.loads((p/'scene_spec.json').read_text(encoding='utf8'))['room']['size'] if (p/'scene_spec.json').exists() else json.loads((p/'layout.json').read_text(encoding='utf8'))['room_m']);cam=mj.MjvCamera();cam.lookat[:]=[size[0]/2,size[1]/2,.3];cam.distance=max(size[:2])*1.55;cam.azimuth=90;cam.elevation=-90
 with mj.Renderer(m,height=2000,width=2000) as render:
  render.update_scene(d,camera=cam,scene_option=opt);Image.fromarray(render.render()).save(O/'renders'/f'{key}_mujoco_plan.png')
  cam.distance=max(size[:2])*1.92;cam.azimuth=105;cam.elevation=-70
  render.update_scene(d,camera=cam,scene_option=opt);Image.fromarray(render.render()).save(O/'renders'/f'{key}_mujoco_overview.png')
 mg=mj.MjModel.from_xml_path(str(p/'scene_g1.xml'));dg=mj.MjData(mg);mj.mj_forward(mg,dg)
 rep['g1_compile']={'passed':True,'nbody':mg.nbody,'nq':mg.nq,'nkey':mg.nkey,'note':'Compilation and initial forward only; no walking/manipulation policy tested.'}
 report[key]=rep
 (O/'reports/validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
 print('VALIDATED',key,rep['settling_10s'],flush=True)
