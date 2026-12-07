"""Build a local review gallery for task layout changes, not task execution results."""
from pathlib import Path
import json,html
R=Path(__file__).resolve().parents[1];O=R/'artifacts/task40_layout_revision';rows=json.loads((O/'validation.json').read_text())
labels={'office':'办公室','retail':'零售','factory':'工厂','reference_apartment':'参考公寓'}
notes={
'H01':'纸箱靠近桌边；移开前方水瓶，机器人从操作侧面对箱子。','H02':'中空弧面陶瓷碗，摆在餐桌靠水池的一侧。','H03':'倾倒洗手液移至卫生间洗手台实体边缘。','H04':'床上玩偶移到床沿。','H05':'带杯把与壁厚的杯子，靠桌边摆放。','H06':'地面玩偶远离床，留出弯腰空间。','H07':'检查洗衣机门与墙；V10 洗衣机调整到客厅阳台可操作处。','H08':'垃圾桶避开餐桌与冰箱之间的通道。','H09':'收纳箱缩小至 44×32×23 cm；玩偶、箱子和目标桌位于卧室。','H10':'瓶子靠桌边，垃圾桶前方留出踩踏空间。',
'O01':'胶带直径放大 35%、厚度增加 50%；收纳筐两端增加长条握孔。','O02':'马克笔与笔筒靠近，均靠桌边。','O03':'白板靠近任务桌；白板擦放到邻近桌面。','O04':'全部柜门、门把手和铰链已删除；9 个文件紧密直立排列，目标文件斜放。','O05':'办公收纳筐统一材质与造型，无提手。','O06':'办公椅任务保留，检查机器人站位。','O07':'双开门文件柜保留，检查初态。','O08':'靠垫厚度增加 65%，宽度仍为 40 cm。','O09':'远距离文件盒任务保留。','O10':'白板内容下移至 0.98–1.10 m；已验证接触擦除机制，完整抓取擦除任务尚未通过。',
'R05':'瓶装饮料移到柜台可操作边缘。','R09':'地面购物篮靠近收银台。','R10':'篮内三件商品错开，消除重叠。',
'I01':'粗管放大 60%，靠工作台前沿；机器人从台前接近。','I02':'细管放大 70%，靠工作台前沿。','I03':'异形零件放大 70%，靠工作台前沿。','I04':'货架箱子前移至可操作边缘。','I05':'传送带箱子靠近操作侧；货架库存前移。','I09':'双层小车移到工位旁，筐放上层台面。','I10':'搬箱任务位于码垛区，平板小车放在旁边。'}
notes.update(json.loads((R/'artifacts/task40_revision_20261029/changes.json').read_text()))
bad=sum(bool(r['initial_penetrations_over_2mm']) for r in rows);settled=sum(bool(r['after_0_3s_penetrations_over_2mm']) for r in rows)
page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>40 任务 · 布局修订</title><style>body{font:16px/1.6 system-ui,"Noto Sans CJK SC",sans-serif;background:#e9edf0;color:#182a38;margin:0}header{padding:28px 4%;background:#162e42;color:white}main{max-width:1500px;margin:auto;padding:24px}article{background:white;padding:22px;margin:22px 0;border-radius:12px;scroll-margin-top:15px}.images{display:grid;grid-template-columns:1fr 1fr 1fr;gap:12px}img{width:100%;object-fit:contain;background:#dce2e5}figure{margin:0}figcaption{font-size:14px}button,select{font:inherit;padding:9px;margin:8px 6px 0 0}code{font-size:13px;overflow-wrap:anywhere}a{color:#2877b0}.status{color:#286549}.warn{color:#9e4d1f}@media(max-width:900px){.images{grid-template-columns:1fr}}</style><header><h1>40 个任务 · 场景布局修订</h1><p>Blender 源资产 → MuJoCo 物理 → Isaac RTX 渲染</p><p>50 个场景任务组合：两套住宅各 10 个，办公室、零售、工厂各 10 个。</p></header><main>'''
page+=f'<p>初态碰撞检查：{len(rows)-bad}/50 无超过 2 mm 的动态接触穿透；0.3 秒物理落稳后：{len(rows)-settled}/50。</p><p>检查包含机器人与场景、可动物体之间的实际碰撞接触。脚底正常地面接触不计；固定构件间的装配重叠不属于此物理接触检查。图片为实际初态渲染。此次不是完整操作控制器的成功测试。</p><p><a href="validation.json">详细验证记录</a> · <a href="isaac_validation.json">双引擎同步记录</a></p><select id="filter"><option value="">全部场景</option>'+''.join(f'<option value="{k}">{v}</option>' for k,v in labels.items())+'</select><input id="search" placeholder="输入任务编号，如 H03" style="font:inherit;padding:9px">'
for r in rows:
 sc,t=r['scene'],r['task'];folder=f'{sc}_{t}';status='初态通过' if not r['initial_penetrations_over_2mm'] else '需检查'
 page+=f'<article data-scene="{sc}" data-task="{t}"><h2>{t} · {labels[sc]}</h2><p>{html.escape(r["instruction"])}</p><p>{notes.get(t,"保留原任务资产，检查操作侧站位与初始碰撞。")}</p><p class="status">{status} · 机器人站位 {r["robot_spawn"]["xy"][0]:.2f}, {r["robot_spawn"]["xy"][1]:.2f}</p><div class="images">'
 for f,label in [('mujoco.png','MuJoCo · 操作侧视图'),('isaac.png','Isaac RTX · 同一物理初态'),('top.png','MuJoCo · 局部俯视图')]:page+=f'<figure><a href="{folder}/{f}"><img loading="lazy" src="{folder}/{f}"></a><figcaption>{label}</figcaption></figure>'
 page+=f'</div><details><summary>验证与启动命令</summary><a href="{folder}/result.json">验证 JSON</a><p><code>cd /home/wbc/projects/humanoidbench &amp;&amp; .isaac-venv/bin/python dual_engine_view.py {sc} --robot --task {t} --controller wbc</code></p></details></article>'
page+='''</main><script>function update(){for(let a of document.querySelectorAll('article'))a.hidden=(filter.value&&a.dataset.scene!==filter.value)||!a.dataset.task.includes(search.value.toUpperCase())}filter.onchange=update;search.oninput=update;</script></html>'''
(O/'index.html').write_text(page)
