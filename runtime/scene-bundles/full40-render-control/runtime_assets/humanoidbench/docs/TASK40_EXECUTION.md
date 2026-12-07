# 40任务操作控制与实测

入口为 `tools/execute_task40.py`。`humanoidbench/execution/plans.py` 定义全部40个任务（40个场景组合）的完整动作序列；`controller.py` 用 GR00T WBC 驱动下肢、阻尼最小二乘IK驱动手臂、Dex3关节目标完成闭合与释放。包括接近、抓取、持物、放置、接触开门、扶正、磁吸、擦拭、脚踏开盖、推行和穿门。导航使用碰撞占据网格与A*；这一脚本策略不等同于经过训练和标定的可靠操作策略。

`evaluator.py` 从实际MuJoCo接触、物体位姿/速度、关节角和白板覆盖率计算阶段条件。控制器动作时间结束不能直接算成功。依赖阶段失败会中止后续动作并标为SKIPPED；完整成功要求所有阶段通过、无跌倒或求解器异常。放置最终状态还会复核，防止后续动作造成物体掉落。

旧版执行报告已按要求删除。当前40个任务的完整策略成功率尚未重新验证；任务初态和静置检查不能视为机器人完成任务。

每次任务只在初始化时设置机器人站位、朝向和WBC名义站姿；物体保留Blender导出的任务初态。机器人站位经碰撞检查，允许脚底与地面接触；不从所有场景的默认远端出生点开始。仿真开始后不改写物体位姿、不焊接物体、不添加辅助搬运力。原有白板磁吸及踏板联动属于环境机制并保留。模型资产未改动，遵循Blender为唯一资产源。

原 `g1_box_lift_wbc` 成功片段曾调整纸箱位置并初始化预抓取关节姿态；本轮不沿用这些简化，不能将原片段的成功外推为完整I10任务成功。

## 复现

```bash
cd <LOCAL_WORKSTATION_PATH>
.venv/bin/python tools/execute_task40.py --scene office
.venv/bin/python tools/execute_task40.py --scene retail
.venv/bin/python tools/execute_task40.py --scene factory
.venv/bin/python tools/execute_task40.py --scene reference_apartment
.venv/bin/python tools/execute_task40.py --scene reference_apartment
# 单项可加 --task O01；输出隔离可加 --output artifacts/another_run
.isaac-venv/bin/python tools/render_task40_isaac.py
.venv/bin/python tools/report_task40_manipulation.py
.venv/bin/python tools/validate_task40_videos.py
.venv/bin/python -m unittest discover -s tests -p test_task40_execution.py
```

MuJoCo视频为10fps，Isaac渲染回放为5fps；均来源于实际轨迹，PhysX不参与回放。每项包含 `result.json`、本次执行的 `program.json`、`metrics.json`、`trajectory.npz`、两种引擎视频和同步检查。重复尝试保存在 `attempt_history`。各结果记录所用控制器哈希或归档版本；当前源码还包括迭代后的目标区域与最终放置复核，失败前未执行到这些动作不能算已验证。

## 判定要点

- 抓持/提起：较初始支撑面抬升超过8cm，所需手/手臂有接触，无环境支撑，持续1秒。双臂抱持允许肘部接触；单手任务要求手/腕接触；提手任务还要求接触点靠近提手。
- 放置：物体包围盒位于目标区，支撑接触、脱手、线速度低于0.08m/s且角速度低于0.25rad/s，持续1秒。入筐用容器内部区，I09选双层车上层台面，水池使用盆底而非柜板。
- 开门：观察到把手接触，关节较初态转动超过0.65rad，维持0.6秒。
- 推行：出现机器人接触、物体位移超过0.5m，进入距目标0.2m内并低速停止。手推车未指定坐标的任务以初态向世界Y方向1m为明确测试目标。
- 踏板/擦拭：要求脚接触及桶盖打开、松脚后复位；擦拭要求真实接触驱动的笔迹清除达到70%。
- R10停靠区为中心半径30厘米、最低实际净推进1.20米；保留真实推把控制和推行到停靠区的历史，不要求购物车停稳或驻留；两盒独立记录受控出篮及最终由指定收银台实际台面承重、完全释放并连续稳定至少1秒（无需整盒包围框进入小目标区，允许边缘悬出），允许提前取盒、同时或叠放搬运，以及到区后购物车移离；抬车/倾斜、后退、横移及车头朝向仅记录；O07/O09检查单手竖取；I09/H09检查容器内容物，I10检查推车后的箱子支撑状态。

判定阈值与控制参数仍需要进一步任务标定。现有结果明确证明该初版策略未完成任务，不能用于宣称任务基准成功率或部署到真机。
