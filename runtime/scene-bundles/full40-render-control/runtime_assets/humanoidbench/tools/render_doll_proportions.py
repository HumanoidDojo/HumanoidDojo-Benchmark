import os;os.environ.setdefault('MUJOCO_GL','egl')
import sys,json
from pathlib import Path
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
import numpy as np,mujoco
from PIL import Image
from humanoidbench.env import SceneEnv
from humanoidbench.execution.geometry import Geometry
O=R/'artifacts/doll_proportions';views=[]
for task,body,label in [('H04','H_doll_bed','H04 床上玩偶'),('H06','H_doll_floor','H06 / H09 共用趴姿小狗'),('H09','H_doll_small','H09 小玩偶')]:
 with SceneEnv('reference_apartment',task=task) as e:
  lo,hi=Geometry(e).bounds(body);cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=(lo+hi)/2;cam.distance=max(.45,float(max(hi-lo))*2.7);cam.azimuth=35 if body=='H_doll_floor' else 90 if body=='H_doll_small' else 270;cam.elevation=-28 if task=='H06' else -45;e.camera=lambda *a:cam
  Image.fromarray(e.render(width=800,height=700)).save(O/(body+'.png'));views.append(f'<figure><img src="{body}.png"><figcaption>{label}</figcaption></figure>')
(O/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>最新玩偶比例</title><style>body{margin:32px;background:#edf1f5;color:#203247;font:18px/1.7 sans-serif}section{display:flex;gap:16px}figure{flex:1;margin:0}img{width:100%;border-radius:12px}a{color:#175ca0}</style><h1>最新玩偶比例</h1><p>H06/H09 共用的大熊已更换为细腰趴姿小狗；其余两个小玩偶保持原有比例。所有玩偶均未启用体积挤压形变。下图为实际 MuJoCo 初始状态。</p><section>'''+''.join(views)+'''</section><p><a href="../prone_puppy/index.html">查看趴姿小狗细节与验证</a> · <a href="../scenes_tasks_atlas/index.html">最新四环境 / 40 任务图</a></p></html>''')
(R/'artifacts/deformable_plush/index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>挤压形变已取消</title><body style="font:20px/1.8 sans-serif;margin:48px"><h1>玩偶挤压形变已取消</h1><p>此前的夹压视频不再代表当前模型。全部玩偶头部已缩小 25%，身体扩大 25%。</p><a href="../doll_proportions/index.html">查看当前玩偶模型与仿真图 →</a></body></html>''')
print(O/'index.html')
