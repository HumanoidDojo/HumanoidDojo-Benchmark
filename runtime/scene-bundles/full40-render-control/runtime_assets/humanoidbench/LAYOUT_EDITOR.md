# MuJoCo 鼠标布局编辑

在 MuJoCo 窗口编辑，Isaac 窗口只接收同步结果。无需 F6，也无需输入物体名称。

```bash
cd <LOCAL_WORKSTATION_PATH>
.venv/bin/python -m humanoidbench view reference_apartment --backend mujoco --robot --task H06
```

- 双击物体：选择整个物体或家具，娃娃部件会自动选中整只娃娃。
- 按住选中物体上的鼠标左键拖动：保持高度，在水平面移动。一次拖动算一次操作。
- Delete：删除；Ctrl+Z：撤销，包括恢复被删除的物体。
- Ctrl+S：保存到 Blender，重新导出 MuJoCo 和 Isaac，成功后自动重载。
- 右键拖动：旋转视角；中键拖动：平移视角；滚轮：缩放。
- 1：俯视；2：总览；F：聚焦物体；Esc：取消选择。

右侧有可点击按钮：移动步长 1/2/5/10 cm，X/Y/Z 正负方向移动；旋转步长 5/15/45/90°，顺时针和逆时针。移动轴为世界坐标，不随视角变化。方向键移动 X/Y，PageUp/PageDown 改高度，Q/E 旋转。

保存范围默认是当前任务，可在尚无未保存修改时切换成整个场景。不带 `--task` 启动时只有场景范围。保存前可用“放弃修改”恢复本次编辑的初态。任务必需物体禁止删除，但可以移动。

## Isaac 自动同步

另开一个终端运行同场景、同任务：

```bash
cd <LOCAL_WORKSTATION_PATH>
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -m humanoidbench view reference_apartment --backend dual --robot --task H06
```

拖动、固定步长移动、旋转、删除和撤销会通过本地预览通道同步，Isaac 自动暂停物理推进。任务范围的预览只作用于同任务；场景范围可同步同场景的其他任务。未保存预览不改 Blender 文件，关闭 MuJoCo 编辑窗口后预览恢复；只有 Ctrl+S 才永久保存。预览消息过期或版本不匹配不会套到新模型。

保存流程继续备份源文件、导出两套引擎并验证；失败不发布更新，原文件恢复。成功后两边自动重启加载，保留任务与视角并暂停，旧物理状态不会套到新几何上。

拖动没有自动吸附、自动落地或自动避碰；可用俯视及升降按钮检查位置。家具自身门、抽屉随整体移动，独立放在家具上的物体需分别移动。静态汇总网页需要重新渲染报告，不能代替实时窗口。
