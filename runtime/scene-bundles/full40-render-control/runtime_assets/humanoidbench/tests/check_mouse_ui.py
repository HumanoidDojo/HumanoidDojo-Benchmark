"""Run under Xvfb: actual picking, drag callbacks, history, buttons and paired preview."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from types import SimpleNamespace
import numpy as np,glfw,mujoco,json
from PIL import Image
from humanoidbench.mouse_view import MouseView
from humanoidbench.env import SceneEnv
from humanoidbench.layout_preview import Receiver
from humanoidbench.dual_engine import DualEngine
from pxr import Usd
args=SimpleNamespace(scene='reference_apartment',task='H06',robot=True,layout=True,smoke_frames=0)
a=MouseView(args)
try:
 a.cam.lookat[:]=a.d.xpos[a.m.body('H_doll_floor').id]+[0,0,.2];a.cam.distance=1.7;a.cam.elevation=-80;a.cam.azimuth=90;a.render();x,y=a.vw/2,a.h/2
 name,p=a.pick(x,y);assert name=='H_doll_floor',(name,p)
 glfw.set_cursor_pos(a.window,x,y)
 for _ in range(2):a.mouse(a.window,glfw.MOUSE_BUTTON_LEFT,glfw.PRESS,0);a.mouse(a.window,glfw.MOUSE_BUTTON_LEFT,glfw.RELEASE,0)
 assert a.selected and a.editor.selected[0]=='H_doll_floor'
 b=a.editor.selected[2];initial=a.d.xpos[b].copy();a.mouse(a.window,glfw.MOUSE_BUTTON_LEFT,glfw.PRESS,0);a.motion(a.window,x+60,y+20);a.mouse(a.window,glfw.MOUSE_BUTTON_LEFT,glfw.RELEASE,0)
 moved=a.d.xpos[b].copy();assert np.linalg.norm(moved-initial)>.02 and abs(moved[2]-initial[2])<1e-8;assert len(a.editor.undo)==1
 # Independently loaded Isaac render stage receives unsaved changes and undo.
 stage=Usd.Stage.Open('isaac_assets/reference_apartment/dual_render.usdc');eng=DualEngine('reference_apartment',stage,task='H06');receiver=Receiver(eng.env)
 a.publisher.send(a.editor.changes,a.editor.scope,True);assert receiver.poll();eng.sync();assert np.allclose(eng.env.data.xpos[eng.env.model.body('H_doll_floor').id],moved);assert eng.pose_error()['position_m']<1e-5
 a.key(a.window,glfw.KEY_Z,0,glfw.PRESS,glfw.MOD_CONTROL);assert np.allclose(a.d.xpos[b],initial)
 a.publisher.send(a.editor.changes,a.editor.scope,True);receiver.poll();eng.sync();assert np.allclose(eng.env.data.xpos[eng.env.model.body('H_doll_floor').id],initial)
 # Delete task object is protected; an optional chair can be deleted and undone.
 a.act('delete');assert b not in a.e.layout_deleted
 a.editor.command('SELECT:accent_chair');a.selected=True;a.key(a.window,glfw.KEY_DELETE,0,glfw.PRESS,0);chair=a.m.body('accent_chair').id;assert chair in a.e.layout_deleted
 a.publisher.send(a.editor.changes,a.editor.scope,True);receiver.poll();eng.sync();assert stage.GetPrimAtPath('/World/Bodies/accent_chair').GetAttribute('visibility').Get()=='invisible'
 a.key(a.window,glfw.KEY_Z,0,glfw.PRESS,glfw.MOD_CONTROL);assert chair not in a.e.layout_deleted
 a.publisher.send(a.editor.changes,a.editor.scope,True);receiver.poll();eng.sync();assert stage.GetPrimAtPath('/World/Bodies/accent_chair').GetAttribute('visibility').Get()!='invisible'
 a.editor.command('SELECT:H_doll_floor');a.selected=True;a.act('step:0.05');a.act('move:0:1');assert abs(a.d.xpos[b,0]-initial[0]-.05)<1e-8
 a.act('angle:45');a.act('rotate:1');assert len(a.editor.undo)==2
 saved=[];a.editor.save=lambda:saved.append(a.editor.request());a.key(a.window,glfw.KEY_S,0,glfw.PRESS,glfw.MOD_CONTROL);assert saved and 'H_doll_floor' in saved[0]['changes']['poses']
 a.message='交互验证完成（未写入正式场景）';a.render();fw,fh=glfw.get_framebuffer_size(a.window);pixels=np.zeros((fh,fw,3),np.uint8);mujoco.mjr_readPixels(pixels.ravel(),None,mujoco.MjrRect(0,0,fw,fh),a.ctx);out=Path('artifacts/mouse_layout');out.mkdir(exist_ok=True);Image.fromarray(pixels[::-1]).save(out/'editor.png')
 a.publisher.close();assert not receiver.poll();assert np.allclose(eng.env.data.xpos[eng.env.model.body('H_doll_floor').id],initial);eng.close()
 print('PASS: actual pick, double click, planar drag, one-step undo, guarded delete, 5cm/45deg controls, Ctrl+S request, Isaac preview/delete/undo/expiry')
finally:a.close()
