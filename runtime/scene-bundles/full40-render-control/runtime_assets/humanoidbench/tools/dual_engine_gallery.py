"""Render matching MuJoCo initial states and publish the real RTX captures."""
from pathlib import Path
import sys,json,math,html
import numpy as np
from PIL import Image
import mujoco
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R))
from humanoidbench.env import SceneEnv,SCENES
out=R/'artifacts/dual_engine';out.mkdir(exist_ok=True)
for key,label in SCENES.items():
 with SceneEnv(key,robot=True) as e:
  x,y=e.size[:2];delta=np.array([2,-max(x,y)*.55,max(x,y)*1.9]);cam=mujoco.MjvCamera();mujoco.mjv_defaultCamera(cam);cam.lookat[:]=[x/2,y/2,.4];cam.distance=np.linalg.norm(delta);cam.azimuth=np.degrees(np.arctan2(-delta[1],-delta[0]));cam.elevation=-np.degrees(np.arctan2(delta[2],np.linalg.norm(delta[:2])));e.model.vis.global_.fovy=np.degrees(2*np.arctan(27/(2*35)));e.camera=lambda *a:cam
  Image.fromarray(e.render(width=1200,height=900)).save(out/f'{key}_mujoco.png')
sections=[]
for key,label in SCENES.items():
 report=out/f'{key}_validation.json';summary=json.loads(report.read_text()) if report.exists() else {}
 stamp=(out/f'{key}.png').stat().st_mtime_ns if (out/f'{key}.png').exists() else 0
 sections.append(f'<section><h2>{label}</h2><div class="pair"><figure><img src="{key}_mujoco.png"><figcaption>MuJoCo 物理状态 + 原生渲染</figcaption></figure><figure><img src="{key}.png?v={stamp}"><figcaption>同一 MuJoCo 初态 → Isaac RTX 渲染</figcaption></figure></div><p><a href="{key}_validation.json">Isaac 实机同步检查</a> · <code>.venv/bin/python -m humanoidbench view {key} --backend dual --robot</code></p></section>')
(out/'index.html').write_text('''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>双引擎 · MuJoCo + Isaac RTX</title><style>body{margin:28px;background:#e9edf2;color:#182d43;font:17px "Noto Sans CJK SC",sans-serif;line-height:1.7}section{background:white;padding:20px;margin:24px 0;border-radius:12px}.pair{display:flex;gap:18px}figure{flex:1;margin:0;min-width:0}img{width:100%}code{font-size:14px}a{color:#235ba0}@media(max-width:850px){.pair{display:block}}</style><h1>MuJoCo 物理仿真 → Isaac Sim RTX 图像</h1><p><a href="../g1_box_lift/index.html">G1 箱子搬起：实际执行视频与验证结果（骨盆固定夹具）</a></p><p>五套 Blender 主场景，G1 EDU + 双侧 Dex3。MuJoCo 是唯一物理引擎；Isaac 舞台移除 PhysX 关节、刚体和碰撞，只同步渲染。画面为实际引擎截图，使用同一初态和匹配的总览相机。</p><p><a href="../../docs/DUAL_ENGINE.md">实现与启动说明</a> · <a href="state_validation.json">50 个场景任务初态和状态验证</a> · <a href="../tasks40/index.html">40 个任务列表</a> · <a href="https://github.com/physical-superintelligence-lab/SIMPLE">参考源码 SIMPLE</a></p><p>运行 <code>.venv/bin/python launch.py</code>，选择“双引擎”。面板保留开门、移动、撤销、保存、恢复、暂停和视角按键。默认路径追踪；更快预览使用 <code>dual_engine_view.py --realtime</code>。没有附加自主行走、平衡或抓取策略。</p>'''+''.join(sections)+'</html>')
print(out/'index.html',flush=True)
