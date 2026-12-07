"""MuJoCo-native GLFW layout window: selection, planar dragging and clickable controls."""
import time,os,sys,textwrap
import numpy as np
import mujoco,glfw
from PIL import Image,ImageDraw,ImageFont
from .env import SceneEnv,ROOT
from .layout import LayoutEditor
from .live_reload import Watcher,keep_view,take_view
from .layout_preview import Publisher

class MouseView:
 def __init__(self,args):
  self.args=args;self.e=SceneEnv(args.scene,robot=args.robot,task=args.task);self.m,self.d=self.e.model,self.e.data
  self.editor=LayoutEditor(self.e);self.editor.active=True;self.watcher=Watcher(ROOT,args.scene);self.publisher=Publisher(ROOT,args.scene,args.task,self.editor.sha)
  self.running=False;self.selected=False;self.drag=None;self.camera_button=None;self.last_click=(-10,0,0);self.last_xy=(0,0);self.message='双击物体选中，然后按住左键拖动';self.preview=False;self.reload=False;self.frames=0;self.buttons=[];self.fonts={};self.step=.02;self.turn=15
  if not glfw.init():raise RuntimeError('GLFW init failed: desktop display required')
  self.window=glfw.create_window(1360,900,'MuJoCo | Layout editor',None,None)
  if not self.window:glfw.terminate();raise RuntimeError('Cannot create MuJoCo window')
  glfw.set_window_size_limits(self.window,1000,900,glfw.DONT_CARE,glfw.DONT_CARE)
  glfw.make_context_current(self.window);glfw.swap_interval(1)
  self.scn=mujoco.MjvScene(self.m,maxgeom=30000);self.ctx=mujoco.MjrContext(self.m,mujoco.mjtFontScale.mjFONTSCALE_150);self.cam=self.e.camera('overview');self.opt=mujoco.MjvOption();self.opt.geomgroup[2]=self.opt.geomgroup[5]=0;self.opt.sitegroup[:]=0
  saved=take_view('mujoco',args.scene)
  if saved:
   self.cam.lookat[:]=saved['lookat']
   for a in ('distance','azimuth','elevation'):setattr(self.cam,a,saved[a])
   self.editor.scope=saved.get('scope',self.editor.scope)
  glfw.set_mouse_button_callback(self.window,self.mouse);glfw.set_cursor_pos_callback(self.window,self.motion);glfw.set_scroll_callback(self.window,self.scroll);glfw.set_key_callback(self.window,self.key)
  self.resize();self.update_scene()
 def resize(self):
  self.w,self.h=glfw.get_window_size(self.window);fw,fh=glfw.get_framebuffer_size(self.window);self.sx=fw/max(1,self.w);self.sy=fh/max(1,self.h);self.side=min(330,max(250,self.w//3));self.vw=max(1,self.w-self.side);self.viewport=mujoco.MjrRect(0,0,int(self.vw*self.sx),fh)
 def update_scene(self):mujoco.mjv_updateScene(self.m,self.d,self.opt,None,self.cam,mujoco.mjtCatBit.mjCAT_ALL,self.scn)
 def pick(self,x,y):
  if x>=self.vw:return None,None
  self.update_scene();point=np.zeros(3);gid=np.array([-1],np.int32);fid=gid.copy();sid=gid.copy()
  b=mujoco.mjv_select(self.m,self.d,self.opt,self.viewport.width/max(1,self.viewport.height),x/self.vw,1-y/self.h,self.scn,point,gid,fid,sid)
  while b>0:
   name=self.m.body(b).name
   if name in self.editor.names and b not in self.e.layout_deleted:return name,point
   b=int(self.m.body_parentid[b])
  return None,None
 def ray_plane(self,x,y,z):
  # Perspective ray from the same averaged GL camera used by mjv_select.
  pos=np.zeros(3);forward=np.zeros(3);up=np.zeros(3);mujoco.mjv_cameraInModel(pos,forward,up,self.scn);forward/=np.linalg.norm(forward);up/=np.linalg.norm(up);right=np.cross(forward,up)
  c=self.scn.camera[0];near=c.frustum_near;ty=(c.frustum_top-c.frustum_bottom)/(2*near);aspect=self.viewport.width/max(1,self.viewport.height)
  ray=forward+right*((2*x/self.vw-1)*aspect*ty)+up*((1-2*y/self.h)*ty)
  if abs(ray[2])<1e-5:return None
  t=(z-pos[2])/ray[2]
  return pos+t*ray if t>0 else None
 def finish_drag(self):
  if self.drag and self.drag['changed']:
   self.editor.undo.append(self.drag['before']);self.editor.undo=self.editor.undo[-100:];self.preview=True
  self.drag=None
 def act(self,action):
  try:
   self.finish_drag()
   if action=='run':
    if self.editor.changes['poses'] or self.editor.changes['deleted']:raise ValueError('请先 Ctrl+S 保存或放弃布局修改，再运行仿真')
    self.running=not self.running;return
   if action=='top':self.cam=self.e.camera('top');return
   if action=='overview':self.cam=self.e.camera('overview');return
   if action=='focus' and self.selected:self.cam.lookat[:]=self.d.xpos[self.editor.selected[2]];self.cam.distance=2;return
   if action=='walls':self.opt.geomgroup[3]=not self.opt.geomgroup[3];return
   if action.startswith('step:'):self.step=float(action.split(':')[1]);return
   if action.startswith('angle:'):self.turn=float(action.split(':')[1]);return
   self.running=False
   if action=='scope':self.editor.command('TAB');self.message='保存范围：'+self.editor.scope;return
   if action=='save':
    if not self.editor.changes['poses'] and not self.editor.changes['deleted']:self.message='没有需要保存的修改';return
    self.editor.save();self.message='正在写回 Blender，并更新双引擎…';return
   if action=='undo':self.editor.command('B');self.message='已撤销上一步'
   elif action=='discard':self.editor.command('R');self.message='已放弃未保存修改'
   else:
    if not self.selected:raise ValueError('请先双击选中物体')
    if action=='delete':self.editor.command('DELETE');self.selected=False;self.message='已删除；Ctrl+Z 可撤销'
    elif action.startswith('move:'):
     _,axis,sign=action.split(':');self.editor.nudge(int(axis),float(sign)*self.step);self.message='已移动'
    elif action.startswith('rotate:'):self.editor.rotate(float(action.split(':')[1])*self.turn);self.message='已旋转'
   self.preview=True
  except (ValueError,OSError) as exc:self.message=str(exc)
 def mouse(self,window,button,action,mods):
  x,y=glfw.get_cursor_pos(window);self.last_xy=x,y
  if action==glfw.RELEASE:
   if button==glfw.MOUSE_BUTTON_LEFT:self.finish_drag()
   self.camera_button=None;return
  if x>=self.vw:
   if button==glfw.MOUSE_BUTTON_LEFT:
    for rect,_,cmd in self.buttons:
     x0,y0,x1,y1=rect
     if x0<=x-self.vw<=x1 and y0<=y<=y1:self.act(cmd);break
   return
  if button in (glfw.MOUSE_BUTTON_RIGHT,glfw.MOUSE_BUTTON_MIDDLE):self.camera_button=button;return
  if button!=glfw.MOUSE_BUTTON_LEFT:return
  if self.editor.process is not None:
   if self.editor.process.poll() in (None,0):self.message='正在保存，请等待自动重载';return
   self.editor.process=None;self.message='上次保存失败，修改仍保留，可继续编辑并 Ctrl+S 重试'
  self.finish_drag();now=time.monotonic();t,px,py=self.last_click;double=now-t<.35 and abs(x-px)+abs(y-py)<12;self.last_click=(now,x,y)
  name,point=self.pick(x,y)
  if double:
   if name:
    self.editor.command('SELECT:'+name);self.selected=True;self.running=False;self.message='已选中 '+name
   else:self.selected=False;self.message='此处没有可编辑的物体'
  if self.selected and name==self.editor.selected[0]:
   anchor=self.ray_plane(x,y,point[2])
   if anchor is not None:self.drag=dict(before=self.editor.capture(),position=self.d.xpos[self.editor.selected[2]].copy(),anchor=anchor,z=float(point[2]),changed=False);self.running=False
 def motion(self,window,x,y):
  oldx,oldy=self.last_xy;self.last_xy=x,y
  if self.drag:
   p=self.ray_plane(x,y,self.drag['z'])
   if p is not None:
    delta=p-self.drag['anchor'];delta[2]=0
    if np.linalg.norm(delta)>1e-5:
     try:self.editor.set_pose(self.drag['position']+delta,record=False);self.drag['changed']=True;self.preview=True;self.message='拖动中：保持高度，沿水平面移动'
     except (ValueError,OSError) as exc:self.message=str(exc)
  elif self.camera_button is not None:
   action=mujoco.mjtMouse.mjMOUSE_ROTATE_V if self.camera_button==glfw.MOUSE_BUTTON_RIGHT else mujoco.mjtMouse.mjMOUSE_MOVE_V
   mujoco.mjv_moveCamera(self.m,action,(x-oldx)/max(1,self.h),(y-oldy)/max(1,self.h),self.scn,self.cam)
 def scroll(self,window,x,y):mujoco.mjv_moveCamera(self.m,mujoco.mjtMouse.mjMOUSE_ZOOM,0,-.05*y,self.scn,self.cam)
 def key(self,window,key,scancode,action,mods):
  if action not in (glfw.PRESS,glfw.REPEAT):return
  if mods&glfw.MOD_CONTROL:
   if key==glfw.KEY_S:self.act('save')
   elif key==glfw.KEY_Z:self.act('undo')
   return
  actions={glfw.KEY_DELETE:'delete',glfw.KEY_1:'top',glfw.KEY_2:'overview',glfw.KEY_F:'focus',glfw.KEY_SPACE:'run',glfw.KEY_LEFT:'move:0:-1',glfw.KEY_RIGHT:'move:0:1',glfw.KEY_UP:'move:1:1',glfw.KEY_DOWN:'move:1:-1',glfw.KEY_PAGE_UP:'move:2:1',glfw.KEY_PAGE_DOWN:'move:2:-1',glfw.KEY_Q:'rotate:1',glfw.KEY_E:'rotate:-1',glfw.KEY_F8:'save'}
  if key==glfw.KEY_ESCAPE:self.finish_drag();self.selected=False
  if key in actions:self.act(actions[key])
 def panel(self):
  scale=self.sx;im=Image.new('RGB',(int(self.side*scale),int(self.h*self.sy)),(236,241,246));draw=ImageDraw.Draw(im);self.buttons=[]
  fontpath='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
  def text(x,y,s,size=15,color='#23384b'):
   pixels=max(1,int(size*scale))
   if pixels not in self.fonts:self.fonts[pixels]=ImageFont.truetype(fontpath,pixels)
   draw.text((int(x*scale),int(y*self.sy)),s,font=self.fonts[pixels],fill=color)
  def row(y,items):
   width=(self.side-24)/len(items)
   for i,(label,cmd) in enumerate(items):
    rect=(12+i*width,y,8+(i+1)*width,y+32);self.buttons.append((rect,label,cmd));draw.rounded_rectangle((int(rect[0]*scale),int(y*self.sy),int(rect[2]*scale),int((y+32)*self.sy)),radius=4*scale,fill='#d3e1ec');text(rect[0]+6,y+4,label)
  text(12,12,'MuJoCo 布局编辑',22);text(12,48,'双击选中 · 左键拖动',17);text(12,74,'右键转视角 · 中键平移 · 滚轮缩放',13)
  selected=self.editor.selected[0] if self.selected else '未选中'
  for i,line in enumerate(textwrap.wrap(selected,30)[:2]):text(12,102+i*20,line)
  text(12,148,'保存范围：'+('当前任务' if self.editor.scope=='task' else '整个场景'))
  row(177,[('切换范围','scope'),('聚焦选中','focus')]);row(220,[('保存 Ctrl+S','save'),('撤销 Ctrl+Z','undo')]);row(260,[('删除 Delete','delete'),('放弃修改','discard')])
  text(12,310,f'固定距离：{self.step*100:g} cm（世界坐标）');row(338,[(f'{n} cm',f'step:{n/100}') for n in (1,2,5,10)])
  row(381,[('X− 左','move:0:-1'),('X+ 右','move:0:1')]);row(421,[('Y− 后','move:1:-1'),('Y+ 前','move:1:1')]);row(461,[('Z− 降','move:2:-1'),('Z+ 升','move:2:1')])
  text(12,511,f'旋转步长：{self.turn:g}°（绕竖直轴）');row(539,[(f'{n}°',f'angle:{n}') for n in (5,15,45,90)]);row(582,[('逆时针 Q','rotate:1'),('顺时针 E','rotate:-1')])
  row(627,[('俯视 1','top'),('总览 2','overview'),('墙显示','walls')]);row(670,[('暂停 / 运行','run')]);text(12,715,'未保存预览 → 同步 Isaac（同任务）',13)
  message=self.editor.status() if self.editor.process else self.message
  for i,line in enumerate(textwrap.wrap(message,27)[:6]):text(12,745+i*21,line,13)
  mujoco.mjr_drawPixels(np.ascontiguousarray(np.asarray(im)[::-1]).ravel(),None,mujoco.MjrRect(self.viewport.width,0,im.width,im.height),self.ctx)
 def render(self):
  self.resize();self.update_scene()
  if self.selected and self.editor.selected[2] not in self.e.layout_deleted:
   b=self.editor.selected[2];g=self.scn.geoms[self.scn.ngeom];mujoco.mjv_initGeom(g,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.018]*3),self.d.xpos[b],np.eye(3).ravel(),np.array([1.,.45,.05,1.]));g.label=self.editor.selected[0];self.scn.ngeom+=1
  mujoco.mjr_render(self.viewport,self.scn,self.ctx);self.panel();glfw.swap_buffers(self.window)
 def loop(self):
  print('LIVE_RELOAD_READY',self.args.scene,flush=True)
  while not glfw.window_should_close(self.window):
   start=time.monotonic();glfw.poll_events()
   if self.running:self.e.step(nstep=8)
   if self.preview:self.publisher.send(self.editor.changes,self.editor.scope)
   if self.watcher.poll(self.editor):self.reload=True;break
   self.render();self.frames+=1
   if self.args.smoke_frames and self.frames>=self.args.smoke_frames:break
   time.sleep(max(0,1/60-(time.monotonic()-start)))
 def close(self):
  if self.reload:keep_view('mujoco',self.args.scene,lookat=list(self.cam.lookat),distance=self.cam.distance,azimuth=self.cam.azimuth,elevation=self.cam.elevation,layout=True,scope=self.editor.scope)
  self.publisher.close();self.ctx.free();self.e.close();glfw.destroy_window(self.window);glfw.terminate()
def run(args):
 app=MouseView(args)
 try:app.loop()
 finally:app.close()
 if app.reload:os.execv(sys.executable,[sys.executable,*sys.argv])
