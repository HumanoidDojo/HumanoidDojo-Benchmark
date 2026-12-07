from pathlib import Path
import json,hashlib
from PIL import Image,ImageDraw
R=Path(__file__).resolve().parents[1];O=R/'artifacts/factory_layout_revision';sha=hashlib.sha256((R/'source/blender_master/factory.blend').read_bytes()).hexdigest();rows=[r for r in json.loads((R/'artifacts/task40_layout_revision/validation.json').read_text()) if r['scene']=='factory'];assert len(rows)==10
for r in rows:
 assert r['source_sha256']==sha and not r['initial_penetrations_over_2mm'] and not r['after_0_3s_penetrations_over_2mm']
 x,y,_=r['camera']['eye'];assert not(x>9.6 and y<3.7)
(O/'validation.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
page='''<!doctype html><meta charset="utf-8"><title>工厂 L 形布局与任务视角</title><style>body{font:18px/1.7 system-ui;background:#edf1f4;color:#243646;max-width:1500px;margin:auto;padding:30px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:18px}figure{margin:0;background:white;padding:14px}img{width:100%}</style><h1>工厂：零件桌左移、右侧外墙局部 L 形</h1><p>最右侧零件桌、料盒及零件保持累计左移240厘米，本次再向俯视图下方平移100厘米，桌高不变。原紧贴零件桌的右前段外墙保持累计向内收240厘米；门对面的横墙本次远离门下移50厘米，在 y=3.7米处接回后方原墙。地面、顶板、踢脚线和横梁同步收边；仓库隔墙、门和其他设备位置不变。</p><p><a href="door_clearance.json">门的完整开启范围检查</a>。桌后净距约23厘米。10个工厂任务根据现有布局重新取景，相机限制在实际L形地面范围内。初态和0.3秒稳定性检查没有超过2毫米的物体穿透；同一结构装配接缝单列。这不是完整操作成功验证。</p><figure><img src="overview.png"><figcaption>当前 MuJoCo 总览</figcaption></figure><h2>工厂10个任务 · 当前 Isaac 初始操作视角</h2><div class="grid">'''
canvas=Image.new('RGB',(960*2,760*5),'#edf1f4');draw=ImageDraw.Draw(canvas)
for i,r in enumerate(rows):
 t=r['task'];p=R/'artifacts/task40_layout_revision'/f'factory_{t}'/'isaac.png';im=Image.open(p).convert('RGB');im.thumbnail((960,720));x=(i%2)*960;y=(i//2)*760;canvas.paste(im,(x,y+30));draw.text((x+15,y+8),t,fill='black')
 page+=f'<figure><img src="../task40_layout_revision/factory_{t}/isaac.png"><figcaption>{t} · {r["instruction"]}</figcaption></figure>'
canvas.save(O/'factory_10_tasks.jpg',quality=93);page+='</div><p><a href="factory_10_tasks.jpg">下载10任务汇总图</a> · <a href="validation.json">检查记录</a> · <a href="../scenes_tasks_atlas/index.html">四场景与40任务汇总</a></p>'; (O/'index.html').write_text(page)
