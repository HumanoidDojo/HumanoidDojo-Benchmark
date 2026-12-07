# Humanoidbench · 最新四环境

仅保留参考公寓、办公室、零售、工厂，共 44 个任务。V10 三居室已单独压缩备份并从运行入口移除。

2026-11-25 工厂 I10 调整：左上角顶层箱恢复，右上角顶层箱放在传送带最左端并旋转90°、宽面朝左。右上目标下层箱沿俯视图上方边缘（世界+Y）外移10厘米：x恢复1.225米，y改为5.7750002米，目标槽位随重置位置更新。I10成功判定只更新评分，不自动终止或冻结，保存、重置和结束由操作者手动选择；未保存片段在重置时仍自动标记discarded。当前评分配置为 `g1_task_scoring_rubric_20261125_i10_upper_edge_manual_finish.json`。验证见 [I10上边缘槽位及手动结束](artifacts/i10_other_edge_manual_finish_20261125/)。

## 启动

```bash
cd <LOCAL_WORKSTATION_PATH>
.venv/bin/python launch.py
# MuJoCo：双击选中、左键拖动、Delete 删除、Ctrl+Z 撤销、Ctrl+S 保存
.venv/bin/python -m humanoidbench view reference_apartment --backend mujoco --robot --task H06
# 双引擎：MuJoCo 物理 + Isaac Sim 图像
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -m humanoidbench view reference_apartment --backend dual --robot --task H06
```

资产以 `source/blender_master/` 中四个 Blender 文件为准。保存布局后自动导出并通知现有程序重载。详见 [编辑说明](LAYOUT_EDITOR.md) 和 [双引擎说明](docs/DUAL_ENGINE.md)。

[当前四场景任务列表](<LOCAL_WORKSTATION_PATH>

2026-11-22 办公任务调整：删除原 O09 文件盒远桌搬运；原 O08 地上靠垫放会议椅改为 **O09，困难**；原 O11 右抽屉取订书机改为 **O08，中**。当前共 **44 个任务、142 个评分阶段**。实体、场景物理资产及历史数据编号保持原状。

[2026-11-21 资产与评分报告（历史任务编号）](artifacts/task_expansion_20261121/index.html)

2026-11-21 新增的抽屉取物任务现编号 O08（中；左墙木质打印机桌柜右抽屉取大号订书机；左右抽屉统一18cm宽圆角环形把手、20mm握杆、后方净空55mm，订书机向柜内移动8cm）、R11（拿扫码枪扫描箱顶条码）、I11–I13（左侧带毂链轮、多孔气动歧管、桥形安装架，任选同类1件转入唯一小推车的共用接收盒）。左侧三类使用 IPD 实物工业件 CAD；右侧三盒保留原工厂粗管、轴件和支架，I01–I03 原任务不变，无 I14–I16。六个蓝色宽浅料盒底面约60×37cm，内部深度约为零件平躺厚度的两倍。共42件单层平放：链轮12件，其余各6件。小车共用接收盒内深6.5cm、外高7.1cm，盒底贴实车板。MuJoCo、原生PhysX与双引擎USD从同源Blender导出；共44任务、142评分阶段。当前评分规范位于 `<LOCAL_WORKSTATION_PATH> 任务列表与评分规则](任务列表与评分规则_20261121.txt)保留当时编号。本次修改前备份位于 `<LOCAL_WORKSTATION_PATH>

V10 备份位于 `<LOCAL_WORKSTATION_PATH>

历史场景副本、旧报告和未引用的旧导出网格已删除。现用公共资产、机器人、控制器、管线工具和许可文件保留。任务视角图与静置检查不表示完整任务执行成功。

全部玩偶已取消体积挤压形变，头部缩至修改前的 75%，身体（含四肢）扩大至 125%；保留原有关节活动与摩擦。Blender 为模型源，MuJoCo 与 Isaac 已同步。见 [最新玩偶比例](artifacts/doll_proportions/index.html)。
