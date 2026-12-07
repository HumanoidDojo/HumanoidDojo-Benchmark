"""Load both formats, restore all fixed cases and verify native tactile sampling."""
import gc,json,hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import mujoco
from fivefinger import ROOT,TASKS,load_model,restore,tactile_sensor

def integration(m,d):
    state=np.empty(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(m,d,state,mujoco.mjtState.mjSTATE_INTEGRATION)
    return state

def arrays(m,d):
    return {n:getattr(d,n).copy() for n in ['qpos','qvel','ctrl','xpos','xmat','geom_xpos']}

def boundary_checks(sensor,m,d):
    # Synthetic contacts at an actual native-layout sample; real physics is untouched.
    before=integration(m,d);poses=arrays(m,d);layout=sensor.layout
    idx=int(layout.gather[0]);hand=int(layout.geoms[idx])
    other=next(g for g in range(m.ngeom) if not layout.robot[int(m.geom_bodyid[g])])
    point=layout.world_points(d)[idx]
    def sample(distance,opposite):
        contact=SimpleNamespace(includemargin=.001,dist=distance,geom=(hand,opposite),pos=point)
        sensor.data=SimpleNamespace(contact=[contact],xpos=d.xpos,xmat=d.xmat)
        return sensor.sample()
    try:
        positive=sample(.0005,other)
        assert positive.max()>0 and positive.max()<=.0005/.015+1e-7
        assert np.all(sample(.002,other)==0)
        assert np.all(sample(.0005,hand)==0)
    finally:sensor.data=d
    assert np.array_equal(before,integration(m,d))
    assert all(np.array_equal(v,getattr(d,n)) for n,v in poses.items())
    return dict(type='synthetic boundary contacts on real layout',positive_distance_inside_margin_max=float(positive.max()),no_overlap_zero=True,self_contact_excluded=True,physics_unchanged=True)

def run():
    report=dict(status='running',mujoco=mujoco.__version__,tasks=[],scope='CPU scene loading, 80 restored cases in each of XML/MJB, native tactile; no renderer, policy control or scoring')
    assert mujoco.__version__=='3.3.1'
    for task in TASKS:
        formats={};reference=[]
        for fmt in ('mjb','xml'):
            m=load_model(task,fmt);d=mujoco.MjData(m);restore(m,d,task,0)
            assert m.nu==69 and float(m.opt.timestep)==.001
            hands=[f'{s}_finger{f}_joint{j}' for s in ('left','right') for f in range(1,6) for j in range(1,5)]
            assert all(mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_JOINT,n)>=0 for n in hands)
            sensor=tactile_sensor(m,d,task,30)
            boundaries=boundary_checks(sensor,m,d)
            a=json.loads((ROOT/'contracts'/task/'30hz.json').read_text());b=json.loads((ROOT/'contracts'/task/'50hz.json').read_text())
            assert a['valid_mask']==b['valid_mask'] and a['schema']==b['schema'] and a['d_max_m']==b['d_max_m']
            cases=[]
            for trial in range(20):
                case=restore(m,d,task,trial);before=integration(m,d);poses=arrays(m,d)
                assert np.isfinite(d.qacc).all()
                tactile=sensor.sample();again=sensor.sample()
                assert tactile.shape==(2,1,24,32) and tactile.dtype==np.float32 and np.isfinite(tactile).all()
                assert tactile.min()>=0 and tactile.max()<=1 and np.array_equal(tactile,again)
                assert np.array_equal(before,integration(m,d))
                assert all(np.array_equal(v,getattr(d,n)) for n,v in poses.items())
                assert np.all(tactile[:,0][~sensor.layout.valid]==0)
                if fmt=='mjb':reference.append(dict(poses=poses,tactile=tactile.copy(),state=before))
                else:
                    ref=reference[trial]
                    assert np.array_equal(ref['state'],before),(task,trial,'integration parity')
                    for n,v in poses.items():assert np.allclose(ref['poses'][n],v,rtol=0,atol=1e-10),(task,trial,n)
                    assert np.allclose(ref['tactile'],tactile,rtol=0,atol=1e-6),(task,trial,'tactile parity')
                cases.append(dict(trial=trial,seed=case['seed'],tactile_min=float(tactile.min()),tactile_max=float(tactile.max()),contacts=int(d.ncon)))
            formats[fmt]=dict(nq=m.nq,nv=m.nv,nu=m.nu,physics_dt=m.opt.timestep,cases=cases,boundary_checks=boundaries)
            del sensor,d,m;gc.collect()
        report['tasks'].append(dict(task=task,formats=formats,xml_mjb_restored_parity=True))
        print('VERIFIED',task,'20 cases x 2 formats',flush=True)
    report['status']='passed'
    return report
