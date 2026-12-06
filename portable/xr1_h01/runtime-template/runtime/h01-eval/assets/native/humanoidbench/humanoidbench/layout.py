"""Source-backed layout editing shared by the MuJoCo and dual-engine viewers."""
import copy, hashlib, json, subprocess, sys, uuid
from pathlib import Path
import numpy as np
import mujoco

ARRAYS = ('body_pos','body_quat','body_gravcomp','geom_contype','geom_conaffinity','geom_rgba','geom_group')

def descendants(m, body):
    ids={body}
    for b in range(body+1,m.nbody):
        if int(m.body_parentid[b]) in ids: ids.add(b)
    return ids

def snapshot_model(m): return {k:getattr(m,k).copy() for k in ARRAYS}
def restore_model(m, state):
    for k,v in state.items(): getattr(m,k)[:]=v

def refresh_constants(e):
    q=e.data.qpos.copy();v=e.data.qvel.copy();t=e.data.time
    mujoco.mj_setConst(e.model,e.data)
    e.data.qpos[:]=q;e.data.qvel[:]=v;e.data.time=t
    mujoco.mj_forward(e.model,e.data)

def pose_body(e, name, pose):
    m,d=e.model,e.data;b=m.body(name).id;j=m.body_jntadr[b]
    p=np.asarray(pose['position'],float);q=np.asarray(pose['quaternion'],float)
    if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or np.linalg.norm(q)<1e-8: raise ValueError('Invalid layout pose')
    q=q/np.linalg.norm(q)
    if j>=0 and m.jnt_type[j]==mujoco.mjtJoint.mjJNT_FREE:
        a=m.jnt_qposadr[j];d.qpos[a:a+7]=np.r_[p,q];v=m.jnt_dofadr[j];d.qvel[v:v+6]=0
    elif m.body_jntnum[b]==0:
        par=m.body_parentid[b];rot=d.xmat[par].reshape(3,3);m.body_pos[b]=rot.T@(p-d.xpos[par]);inv=d.xquat[par].copy();inv[1:]*=-1;out=np.empty(4);mujoco.mju_mulQuat(out,inv,q);m.body_quat[b]=out
    else: raise ValueError('Edit the whole furniture root, not an articulated part')
    refresh_constants(e)

def apply_layout(e, layout):
    e.layout_deleted=set()
    for name,pose in layout.get('poses',{}).items(): pose_body(e,name,pose)
    for name in layout.get('deleted',[]):
        ids=descendants(e.model,e.model.body(name).id);e.layout_deleted.update(ids)
        for b in ids: e.model.body_gravcomp[b]=1
        mask=np.isin(e.model.geom_bodyid,list(ids));e.model.geom_contype[mask]=0;e.model.geom_conaffinity[mask]=0;e.model.geom_rgba[mask,3]=0;e.model.geom_group[mask]=5
    mujoco.mj_forward(e.model,e.data)

def candidates(root, scene):
    meta=json.loads((root/'isaac_assets'/scene/'authoring_manifest.json').read_text())
    excluded=('architecture','world','tile','floor','wall','ceiling','roof','doorframe','window','task_routes','wb_mark')
    return [r['id'] for r in meta['bodies'] if r['parent'] in (None,'world') and r['collisions'] and not r['id'].lower().startswith(excluded) and not r['id'].startswith('g1_')]

def validate_request(root, request):
    scene=request['scene'];source=root/'source/blender_master'/f'{scene}.blend'
    if scene not in ('office','retail','factory','reference_apartment'): raise ValueError('Unknown scene')
    if hashlib.sha256(source.read_bytes()).hexdigest()!=request['source_sha256']: raise ValueError('Blender source changed; reload the viewer before saving')
    scope=request['scope'];task=request.get('task')
    if scope not in ('scene','task') or (scope=='task' and not task): raise ValueError('Task scope requires --task')
    allowed=set(candidates(root,scene));changes=request['changes'];names=set(changes.get('poses',{}))|set(changes.get('deleted',[]))
    if not names or not names<=allowed: raise ValueError('Empty edit or non-editable object')
    meta=json.loads((root/'isaac_assets'/scene/'authoring_manifest.json').read_text());children={r['id']:r['parent'] for r in meta['bodies']}
    deleted=set(changes.get('deleted',[]))
    while True:
        expanded=deleted|{n for n,p in children.items() if p in deleted}
        if expanded==deleted: break
        deleted=expanded
    authored=json.loads((root/'scenes'/scene/'task40_authoring.json').read_text());tasks=json.loads((root/'tasks/catalog40.json').read_text())['tasks']
    relevant=[t for t in tasks if scene in t['scenes'] and (scope=='scene' or t['id']==task)]
    if scope=='task' and not relevant: raise ValueError('Task does not belong to this scene')
    for t in relevant:
        t={**t,**t.get('scene_overrides',{}).get(scene,{})}
        refs={authored['bindings'][n[1:]] if n.startswith('$') else n for n in t['objects']}
        if refs&deleted: raise ValueError(f"{t['id']} requires {', '.join(sorted(refs&deleted))}; cannot delete task objects or their supporting hierarchy")
    for pose in changes.get('poses',{}).values():
        p=np.array(pose['position']);q=np.array(pose['quaternion'])
        if p.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[p,q]).all() or abs(np.linalg.norm(q)-1)>.001: raise ValueError('Invalid pose')
    return deleted

class LayoutEditor:
    def __init__(self,e):
        from .env import ROOT
        self.e=e;self.root=ROOT;self.names=candidates(ROOT,e.scene);self.index=0;self.active=False;self.scope='task' if e.task else 'scene';self.undo=[];self.changes={'poses':{},'deleted':[]};self.job=None;self.process=None
        self.sha=hashlib.sha256((ROOT/'source/blender_master'/f'{e.scene}.blend').read_bytes()).hexdigest();self.message='Layout: no edits';self.base=self.capture()
    @property
    def selected(self):
        if not self.names:return None
        n=self.names[self.index%len(self.names)];return (n,-1,self.e.model.body(n).id)
    def capture(self): return (snapshot_model(self.e.model),self.e.data.qpos.copy(),self.e.data.qvel.copy(),set(getattr(self.e,'layout_deleted',set())),copy.deepcopy(self.changes))
    def restore(self,state):
        model,q,v,deleted,changes=state;restore_model(self.e.model,model);self.e.data.qpos[:]=q;self.e.data.qvel[:]=v;self.e.layout_deleted=deleted;self.changes=copy.deepcopy(changes);refresh_constants(self.e)
    def request(self):return {'scene':self.e.scene,'task':self.e.task['id'] if self.e.task else None,'scope':self.scope,'source_sha256':self.sha,'changes':self.changes}
    def command(self,key):
        if self.process is not None and self.process.poll() not in (None,0):self.process=None
        if self.process is not None:raise ValueError('Save submitted. Reload viewer (F10) after completion; see save status.')
        if key.startswith('SELECT:'):
            name=key.split(':',1)[1].strip()
            if name not in self.names:raise ValueError('Unknown editable object: '+name)
            self.index=self.names.index(name);return
        if key=='TAB':
            if self.changes['poses'] or self.changes['deleted']:raise ValueError('Undo/discard edits before switching save scope')
            if not self.e.task:raise ValueError('Launch with --task to edit a task layout')
            self.scope='scene' if self.scope=='task' else 'task';return
        if key in ('[',']'):self.index=(self.index+(-1 if key=='[' else 1))%max(1,len(self.names));return
        if key=='B':
            if self.undo:self.restore(self.undo.pop())
            return
        if key=='R':self.restore(self.base);self.undo.clear();return
        if key=='F8':self.save();return
        if key in ('F5','F9','SPACE','T','O','P'):
            self.message='Layout preview is paused. Use F8 to save Blender, R to discard, or F6 to leave.';return
        item=self.selected
        if not item:return
        n,_,b=item
        if key not in ('DELETE','J','L','K','I','N','U','Q','E'):return
        before=self.capture()
        try:
            if key=='DELETE':
                self.changes['deleted']=sorted(set(self.changes['deleted'])|{n});self.changes['poses'].pop(n,None);validate_request(self.root,self.request())
                ids=descendants(self.e.model,b);self.e.layout_deleted.update(ids);mask=np.isin(self.e.model.geom_bodyid,list(ids));self.e.model.geom_contype[mask]=0;self.e.model.geom_conaffinity[mask]=0;self.e.model.geom_rgba[mask,3]=0;self.e.model.geom_group[mask]=5
            else:
                if b in self.e.layout_deleted:raise ValueError('Undo deletion before moving this object')
                p=self.e.data.xpos[b].copy();q=self.e.data.xquat[b].copy();moves={'J':(0,-.02),'L':(0,.02),'K':(1,-.02),'I':(1,.02),'N':(2,-.02),'U':(2,.02)}
                if key in moves:axis,delta=moves[key];p[axis]+=delta
                else:
                    angle=np.deg2rad(5)*(1 if key=='Q' else -1);out=np.empty(4);mujoco.mju_mulQuat(out,np.array([np.cos(angle/2),0,0,np.sin(angle/2)]),q);q=out
                pose={'position':p.tolist(),'quaternion':q.tolist()};pose_body(self.e,n,pose);self.changes['poses'][n]=pose
            self.undo.append(before);self.undo=self.undo[-100:];self.message=f'{self.scope}: {n} | {len(self.undo)} edits'
        except Exception:self.restore(before);raise
    def set_pose(self,position,quaternion=None,record=True):
        if self.process is not None:raise ValueError('Saving; wait for automatic reload')
        n,_,b=self.selected
        if b in self.e.layout_deleted:raise ValueError('Undo deletion before moving')
        before=self.capture();q=self.e.data.xquat[b].copy() if quaternion is None else np.asarray(quaternion)
        pose={'position':list(map(float,position)),'quaternion':list(map(float,q))}
        try:pose_body(self.e,n,pose);self.changes['poses'][n]=pose
        except Exception:self.restore(before);raise
        if record:self.undo.append(before);self.undo=self.undo[-100:]
        self.message=f'{self.scope}: {n}'
    def nudge(self,axis,amount):
        p=self.e.data.xpos[self.selected[2]].copy();p[axis]+=amount;self.set_pose(p)
    def rotate(self,degrees):
        b=self.selected[2];q=self.e.data.xquat[b].copy();a=np.deg2rad(degrees)/2;out=np.empty(4);mujoco.mju_mulQuat(out,np.array([np.cos(a),0,0,np.sin(a)]),q);self.set_pose(self.e.data.xpos[b],out)
    def save(self):
        if self.process is not None and self.process.poll() is None:
            raise ValueError('正在保存，请等待完成后再试')
        req=self.request();validate_request(self.root,req);folder=self.root/'artifacts/layout_edits'/uuid.uuid4().hex;folder.mkdir(parents=True);self.job=folder;request=folder/'request.json';request.write_text(json.dumps(req,indent=2))
        with (folder/'build.log').open('w') as log:self.process=subprocess.Popen([str(self.root/'.venv/bin/python'),str(self.root/'tools/save_layout.py'),str(request)],cwd=self.root,stdout=log,stderr=subprocess.STDOUT)
        self.message='Saving Blender and rebuilding both engines...'
    def status(self):
        if self.job and (self.job/'status.json').exists():self.message=json.loads((self.job/'status.json').read_text())['message']
        return self.message
