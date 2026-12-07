# Humanoidbench 项目迁移与接续交接

整理日期：2026-11-21（Asia/Shanghai）。内容依据本 chat 的最终确认、当前源码、导出资产和验收记录。适用于把上下文交给新 Project／新 chat，也用于后续迁移目录或机器。

## 1. 接手时先知道这些

- 实际工作项目是 `<LOCAL_WORKSTATION_PATH> chat 的初始 cwd 曾是 `<LOCAL_WORKSTATION_PATH>
- 本 chat 的场景与任务调整已完成。当前四场景共 **45 个任务、146 个评分阶段**；新增 **O11、R11、I11、I12、I13**，原 40 项任务的阶段和预算保留。
- Blender 主文件是资产源；MuJoCo、原生 Isaac PhysX、MuJoCo＋Isaac RTX 双引擎导出已同步。
- 交接时重新计算了四份 Blender 主文件及办公室／零售／工厂的 native、dual 共六份 USD 的 SHA256，均与最终验收记录一致。
- 后续继续工作时先读取当前文件和下述最终证据；不要因为文件名仍有 `task40`、`catalog40`、`large_handle`、`deep_bins` 就恢复历史方案。

当前总览：[45 任务、资产与评分预览](<LOCAL_WORKSTATION_PATH>

完整任务和各阶段预算：[任务列表与评分规则](<LOCAL_WORKSTATION_PATH>

### 后续更新：H09 头部摄像头与 H10 一致

2026-11-21 用户追加要求：H09 使用与 H10 相同的头部摄像头角度。当前 `g1_humanoidbench_cameras.py` 将参考公寓 H09／H10 共同绑定到原 H10 标定：相对躯干向下俯视 50°、垂直 FOV 70°；相机位置仍为 `g1_torso_link` 局部 `[0.06,0,0.42]`。腕部相机及其他任务的默认视角保持原配置。此项是外部运行时相机配置更新，场景资产与评分预算不变；新启动的 live／采集链生效，历史录制优先遵循已封存的相机元数据。验证记录位于 `artifacts/h09_head_camera_match_h10_20261121/`。

### 后续修复：H09 入箱阶段未解锁抱箱阶段

2026-11-21 从实际 H09 失败记录发现：`H09-01` 属于需持续留存的阶段（`retain=True`），虽然曾满足入箱并持稳条件，却未写入观察器的历史完成表；`H09-02` 的前置检查仅读历史表，因此永久被拦住。已修复外部 `g1_scoring_observer.py`：所有阶段都记录“曾完成”，而 retain 阶段对外显示和终态仍根据当前关系复核。该次修复版本 SHA256 为 `dba567d05bb28aa818368f40e663a2e6b74cfe7c37e54e4c4a71f45cdc49d3a2`。

阶段预算、双手要求、留存／支撑／松手规则、1 s 稳定条件和 2.5 cm 放置容差均未放宽。原回合另有箱体超出桌面目标范围的问题，修复不会自动把旧回合改成成功。受控真实接触正反例、修复前复现、原代码备份和整体回归记录位于 `artifacts/h09_scoring_sequence_fix_20261121/`。已启动的进程仍缓存旧代码，需重新启动采集进程；单纯 reset 不加载修复。

### 最新规则：H09 在指定书桌上放稳即可，允许箱体边缘悬出

随后用户明确追加“解决一下，放稳就行”。H09 的箱子→指定书桌判定已从完整箱体 AABB 入界改为实际桌面支撑判定：箱体物理重心投影在真实桌面内，箱底由该桌面的实际碰撞面承重（至少箱重的 10%，且不低于原接触力门槛），已松手、线速度 ≤0.08 m/s、角速度 ≤0.25 rad/s、小熊仍在箱内，连续稳定 1 s。箱体边缘部分超出桌面不再阻止成功；原 2.5 cm 整体轮廓容差不再用于 H09 的箱子→书桌关系。

搬运到达阶段使用相同桌面位置依据，仍保留先入箱、双手搬运和先获取的历史顺序；其他 44 个任务及 H09 小熊→箱内的判定不变。原 catalog／rubric 已描述“指定书桌支撑、释放、稳定”，无需改动规范字节、阶段预算、质量绑定或其哈希。新放置谓词证据版本为 `h09_stable_table_support_v1`；此版 `g1_scoring_observer.py` SHA256 为 `d674d7332ff030721ab37e0373385f32793ef708785509826bf1c56a9f29c496`，之后又补充了下节的直接放桌到达判定。

15 项真实接触专项正反例位于 `artifacts/h09_stable_table_placement_20261121/stable_table_after.json`。同目录 `recorded_box_pose_validation.json` 用刚才回合保存的箱子／小熊姿态初始化独立实际场景，碰撞包络与原记录一致，旧放置判定为 false、新放置判定为 true；这不是完整轨迹重放或原成绩复算，历史回合保持原记录。上一节旧专项脚本中“超界必拒绝”的断言是当时规则的历史证据，当前应使用新 15 项脚本，不应直接照搬该旧断言。重启采集进程后生效，单纯 reset 不能刷新已导入代码。

### 后续修复：H09 直接放桌也能证明搬运到达

继续核对 `reference_apartment_H09_20261121_184714_1f90fa` 的回合 `cf43c5cb3b5748e8afc93fe7d2bcd474`：新放置规则已加载，双手抱箱阶段已完成，80.10 s 起最终目标也已通过；但到达阶段要求的“小熊稳定在箱内”与“仍持箱到达”未连续同时保持 0.15 s，导致 `H09-03` 未完成，人工 reset 后封存为 `record_review`。小熊仍晃动时 contents 检查会失败，稳定后手已松开，因此单独修最终放置范围仍不足以解决此类直接落桌过程。

现在 `H09-03` 保留原持箱到达路径，并增加可直接测得的到达依据：本回合 `H09-02` 已完成后，箱子由指定书桌的真实桌面承重、已松手、稳定且小熊仍满足箱内留存条件，也可累计到达时间。无需额外在桌上方悬停。仍保留先入箱再双手抱起的前置条件、到达 0.15 s 与最终连续稳定 1 s 的计时；不能仅凭初始就在桌上的箱子或缺失的搬运历史通过。未补写手接触或质量分，阶段与预算不变，其他任务不变。

到达证据版本为 `h09_measured_target_arrival_v2`，直接放桌时 `arrival_evidence=released_stable_on_designated_table`。此到达版观察器 SHA256 为 `5e6644a902de4a698160be577ed7d0a3c972eceae6a4e957c6084c7acc7520c6`，随后又补充下节的装载箱支撑分类修复。备份、原回合诊断、修复前复现及正反例位于 `artifacts/h09_direct_deposit_arrival_20261121/`。新专项 16 项通过，真实 `TaskScorer` 对直接放桌流程给出成功；未虚构缺失的质量分。另已通过原放稳专项 15 项、整体 35 项受控检查及 45 个任务实际初态覆盖。历史成绩未被改写；需要新进程才能加载代码，reset 不会重新导入 Python 模块。

### 最新修复：H09 装载箱内部反力不算环境支撑

20:54 封存回合 `11eb986c6730405b8607ebe239e3731e` 的最终目标已通过，但 `H09-02` 始终未完成。轨迹显示实际左右手持续接触并搬箱约 33.84 s；箱子和小熊的相互挤压产生双向正 Z 接触分量，通用单体支撑分类把小熊误当作箱子的外部托举物，导致 `no_environment_support` 始终为 false。小熊本身只被箱子支撑，没有真实凳／桌／地支撑，不能将这条记录解释为未抱起。

现在仅对 H09 的抱起装载箱阶段，将箱子与指定小熊的完整物理子树视为同一承载组件，逐成员检查组件以外的向上支撑；组件内部反力不再阻止抱起。箱子被桌／凳托住，或小熊单独搭在凳子上，仍判定未离开环境支撑。保留原双侧接触定义、4 cm 搬离条件、先装箱的历史、0.15 s 抱起时长、小熊箱内关系及其速度条件；最终仍需松手、指定桌面承重、整体稳定 1 s，前节直接放桌到达路径保留。

新证据字段 `acquisition_support_policy=h09_loaded_assembly_external_v1`，并分别列出各成员的 `external_upward_support_bodies` 与 `internal_upward_support_bodies`，不伪造手力或阶段完成历史。当前生产 `g1_scoring_observer.py` SHA256 为 `f482d46643653d6f19687b0e88a2fe4677b1bb68999321e5bc047a2abcf03c26`。备份、独立轨迹诊断、真实相互预载的旧版复现和新版 14 项正反例位于 `artifacts/h09_loaded_transport_fix_20261121/`；16 项直接放桌回归、35 项受控检查与 45 项任务初态覆盖也已通过。旧专项中“未装箱但箱体没有外部支撑”的单体布尔断言不再适用于装载组件语义，兼容回归副本位于该目录；历史脚本和报告保留。

评分完成判定使用上述组件语义；质量轨迹的原始单体接触／支撑测量不被删改，也未复算旧分数。版本验收须检查新 PID／新运行目录及实际阶段证据，不能仅依赖 quality trace header 的源码 SHA：现有 header 每回合读取磁盘文件，旧进程仍可能缓存更早的 Python 类。此次运行切换与加载核对见同目录的 `restart_result.json` 和 `completion.json`。

本次已在 0 s 的空闲回合正常退出旧 PID `646944`，确认旧 deferred recording 已封存，66 份已结束回合 JSON 的哈希未改变；仅向这个经 PID／启动时刻／场景／任务校验的进程发送正常 SIGINT。随后沿用原参数与进程环境启动新 PID `764258`，去掉全项目范围的 `--restart-existing`，新运行目录为 `reference_apartment_H09_20261121_210527_36a933`。新进程实际阶段证据已同时出现 `h09_loaded_assembly_external_v1` 和 `h09_measured_target_arrival_v2`，已确认补丁加载；`live_loaded_evidence.json` 仅是加载核对快照，不替代用户后续回合的成功记录。

随后用户操作的新回合 `a0989788eb374853b706195645a6cdeb` 已自动结束为正式 `success`：四阶段分别于 22.08／42.60／85.14／89.22 s 完成，终态、约束与记录有效性均通过。phase2 的完成证据包含新组件支撑规则；该回合 phase3 走原持箱到达路径，直接放桌备选路径仍由专项真实接触测试覆盖。只读验收与原回合 SHA 位于 `live_success_validation.json`，未改写该回合原评分或声称机器人自主执行。

## 2. 用户最终要求与已被替代的版本

| 项目 | 最终状态 | 历史方案的处理 |
|---|---|---|
| 办公室目标家具 | **左边靠墙的木质打印机桌柜**，原右抽屉 | 早期窗边桌方案已撤销 |
| O11 右把手 | 深灰圆角 U 形，外宽 **180 mm**，握杆 **20 mm**，内宽 **140 mm**，后方净空 **55 mm** | 260 mm 宽、28 mm 杆、74 mm 后空属于上一版，已缩小 |
| 相邻左抽屉 | 换成与右边相同的把手 | 左抽屉仍固定，未新增左抽屉开合任务 |
| 订书机 | 大号、便于抓取；初始／重置位置向柜内移动 **80 mm** | 保留最后确认的内移位置 |
| 抽屉真实感 | 保留原木面板，真实柜腔、侧隙、较矮抽屉箱壁和分离滑轨 | 不能恢复填满柜口的视觉面或整体实心碰撞盒 |
| 零售 R11 | 拿起扫码枪，真正满足条码读取事件后成功 | 仅碰箱子、靠近或朝向大致正确均不足以成功 |
| 工厂编号 | **I11–I13 操作面对桌子时左侧三类零件** | I14–I16 已停用；右侧 I01–I03 原任务保留 |
| 工厂零件 | 左侧三类采用真实工业 CAD；右侧三类复用原场景模型 | 早期抽象 KEY／CROSS／SPOOL 等形状不是最终资产 |
| 工厂源料盒 | 六个蓝色宽浅盒，保持整体风格与颜色，底面约 **600×370 mm**，深度为零件平躺厚度的约两倍 | 过高、窄深盒已替换 |
| 零件数量与姿态 | 当前 **42 件，全部单层平躺**；链轮 12 件，其余各类 6 件 | 最初“每盒 3–4 个”已被后来“扩大面积、多摆一些、躺着放”替代；用户曾允许堆叠，但当前实现是单层 |
| 选取规则 | 盒内任意一个对应类型的零件均可计成功 | 不限定最底层、不限定默认索引 0 |
| 接收小车 | 新增取放任务仅有 **1 辆接收车、1 个共用接收盒**；不挡旁门，盒底贴实车板 | 三车三盒等中间方案已替换 |

“一辆小车”指 I11–I13 的专用接收车；工厂原 I08／I09 等旧任务使用的小车保留，不能据此删除全场其他任务车。

## 3. 办公室 O11：当前资产与成功条件

### 3.1 身份和几何

| 内容 | 当前值 |
|---|---|
| 家具 body | `Printer_credenza`（Blender 对象 `Printer credenza`） |
| 活动抽屉 body／joint | `O_desk_right_drawer`／`O_desk_right_drawer_joint` |
| 抽拉方向／范围 | 抽屉局部 `[0,-1,0]`，世界 `+X`；`0–0.32 m` |
| 关节参数 | damping `2.4`，frictionloss `0.7`；初态关闭 |
| 右拉手抓握 site | `O_desk_right_drawer_grasp`，抽屉局部 `[0,-0.325,0.125]` |
| 两侧拉手 | 匹配深灰圆角 U 形，180 mm 外宽、20 mm 杆、4 mm 实际圆角、140×55 mm 净开口 |
| 拉手碰撞 | 每个拉手三个独立实心成员，孔洞真实留空 |
| 订书机 body | `O_stapler`，约 `215×52×90 mm`，`0.26 kg` |
| 订书机当前世界位置 | 约 `[0.35,3.8625,0.5413] m`；相对内移前的世界变化 `[-0.08,0,0] m` |

原左右木面板的几何、材质与外观身份保留。左右侧隙约 10.5／7.5 mm，固定与移动滑轨间隙约 4／2.5 mm；关闭面板上缝约 3 mm，抽屉后壁上方真实开口约 83 mm。

注意：**任务编号 `O11` 与旧任务 O02 使用的记号笔 body `O11` 是不同概念**。不要为了新任务重命名旧 body。

### 3.2 判定

| 阶段 | 满分预算 | 主要条件 |
|---|---:|---|
| `O11-01` 拉开右抽屉 | 36.3636 | 有真实手部／把手操作记录，抽屉打开至少 `0.24 m` |
| `O11-02` 抓取并完全取出 | 36.3636 | 抓持指定订书机、无环境承重，完整碰撞包络退出移动抽屉内腔，留 10 mm 分离余量 |
| `O11-03` 抽屉外持稳 | 27.2727 | 保持手部控制，线速度 ≤`0.08 m/s`、角速度 ≤`0.25 rad/s`，连续 `1 s` |

获取位移门槛为 `0.04 m`，允许水平取出；不要误写成必须垂直抬高 4 cm。相关实现见 `humanoidbench/benchmark_extensions.py::outside_drawer` 和外部 `g1_scoring_observer.py`。

实际 Dex3 受控手部夹具已验证：生产步长 **2 ms**，抽屉打开约 **0.293283 m**，无木面板接触；禁用手部接触的反例中抽屉保持不动。该测试使用真实手部网格和关节、受限腕部滑轨，初始化后不写 qpos、不向抽屉直接施力、不使用吸附约束。

这证明被测接触勾拉可行；未验证完整全身自主接近、平衡、抓取与取出流程，也未执行原生 PhysX Dex3 手部拉动。

当前图：[紧凑双把手实际 RTX 渲染](<LOCAL_WORKSTATION_PATH>

## 4. 零售 R11：扫码资产和事件

- 扫码枪 `R_scanner`：质量 `0.38 kg`，握柄约 `48×44×140 mm`，7 个实际碰撞体。
- 箱子 `R_barcode_box`：`340×280×260 mm`，质量 `0.65 kg`；箱顶 Code128 标签 `200×130 mm`，编码为 `HB-R11-20261121`。
- 枪体局部光学原点 `[0.115,0,0.195]`，光轴 `+X`；标签在箱体局部 `[0,0,0.2612]`，法向 `+Z`。
- 枪／箱重置位置分别为 `[1.77,1.22,0.912]`、`[2.37,1.64,0.912] m`，四元数均为 `[1,0,0,0]`；机器人出生点 `[1.85,0.63]`、yaw `π/2`。

| 阶段 | 满分预算 | 主要条件 |
|---|---:|---|
| `R11-01` 拿起扫码枪 | 16.6667 | 真实手持、离台至少 4 cm、无环境承重 |
| `R11-02` 对准条码 | 33.3333 | 光轴命中正确标签内部，距离 4–45 cm、入射角 ≤45°、无遮挡 |
| `R11-03` 有效读码 | 50 | 有效手持和光轴条件连续维持 0.5 s，产生正确读码事件 |

外观是真实 Code128 条纹几何；当前运行时传感器是 **MuJoCo 几何光线＋已标注编码**，不是 RGB 图像解码或 OCR。实现还检查标签内缩 3 mm、首次命中正确箱体和距离误差 ≤8 mm。

读码事件在本回合锁存。无效帧或采样间隔超过 0.15 s 会打断未完成的驻留；reset 后需调用观察器 `start()` 重建状态，不能仅把 `data.time` 倒退。

## 5. 工厂：六类零件、宽浅盒和共用接收车

面对靠最右墙的零件桌：类型 1–3 在右侧，类型 4–6 在左侧。源盒名称为 `F31_bin_1` 至 `F31_bin_6`。

| 类型 | 模型 | 当前件数 | 平躺厚度／源盒有效内深 | 新任务／候选 body |
|---|---|---:|---|---|
| 1 | 原场景 `F13` 粗管 | 6 | 86.4／172.8 mm | 无新增任务 |
| 2 | 原场景 `F14` 轴件 | 6 | 47.6／95.2 mm | 无新增任务 |
| 3 | 原场景 `F15` L 形支架，侧放 | 6 | 68／136 mm | 无新增任务 |
| 4 | IPD `obj_000008.ply` 带毂链轮，等比 ×1.4 | 12 | 41.902／83.804 mm | I11；`F31_part_4_0` 至 `_11` |
| 5 | IPD `obj_000011.ply` 多孔气动歧管，×1 | 6 | 56.911／113.821 mm | I12；`F31_part_5_0` 至 `_5` |
| 6 | IPD `obj_000020.ply` 桥形安装架，×1 | 6 | 46.228／92.456 mm | I13；`F31_part_6_0` 至 `_5` |

六类源盒底面约 `0.60×0.37 m`，蓝色、圆角口沿、外加强筋、凹握把与整体工业风格保留；当前均单层平躺。原 I01–I03 任务不变。

左侧真实 CAD 原单位为 mm，转米比例 `0.001`；视觉保留孔槽、齿形和原三角面，碰撞采用 CoACD 复合凸分解，三类分别为 80／80／19 个凸包。

来源、固定 revision `1fe57dbe4807598088c145a15c5bf94084e34191`、原 PLY、哈希、缩放、平放变换和许可依据都在以下位置，迁移时一起保留：

- [IPD 来源与许可记录](<LOCAL_WORKSTATION_PATH> CC BY 4.0，同时保留 BOP 概览页旧许可文字差异的说明。
- [CAD 缓存索引](<LOCAL_WORKSTATION_PATH>
- [当前工厂作者记录](<LOCAL_WORKSTATION_PATH>

### 接收车与盒

- 接收车为 `F32_cart`，约 `1.0×0.65 m`，位置约 `[7.0,2.45,0.0005] m`，保留可推动能力，并避开旁门开合和通行空间。
- 唯一共用接收盒为其固定子体 `F32_bin`，车局部位置约 `[-0.08,0,0.680000007] m`。
- 接收盒 **有效内深 65 mm、外高 71 mm**；盒底贴实真实上层车板。此接收盒不适用源盒的“两倍厚度”规则。
- 放置目标局部 bounds 为 `[-0.171,-0.286,0.006]` 到 `[0.171,0.286,0.071]`；不能把评分上界抬到真实盒沿之外。
- 已通过 MuJoCo／原生 PhysX 初态及 5 s 后的真实视觉三角面支撑验证，最大盒底／车板间隙约 `0.01152 mm`。

### I11–I13 判定

三项任务各有三个阶段，预算均约 **28.5714／28.5714／42.8571**：从对应源盒取件 → 持件到共用接收盒 → 入盒、松手、放稳。

任意同类候选可成功，首次可靠获取后锁定候选至回合结束，不可用不同零件拼接阶段成绩。必须有真实手部控制、无环境承重、完整离开源盒；当前实现要求零件碰撞 AABB 完整越过源盒 AABB 外 1 cm。最终完整入盒、有盒底支撑、松手，线速度 ≤0.08 m/s、角速度 ≤0.25 rad/s，连续稳定 1 s。

## 6. 目录与迁移依赖

| 位置 | 内容／重要性 |
|---|---|
| `<LOCAL_WORKSTATION_PATH> | 主项目；接手时以此为工作根 |
| `source/blender_master/*.blend` | 四场景最终作者源；不能只搬 XML／USD |
| `source/`、`asset_library/`、`licenses/` | 原始 CAD、来源、适配缓存、许可和相关源资源 |
| `scenes/` | MJCF、`scene.xml`／`scene_g1.xml`、任务作者元数据与任务设计 |
| `assets_v3/`、`shared_assets/`、`textures_baked/` | 网格、机器人、烘焙纹理；运行依赖 |
| `isaac_assets/` | authored／native／dual USD、映射、哈希、全局 `source_looks.json` |
| `humanoidbench/`、`tools/`、`tasks/`、`layouts/`、`models/`、顶层入口 | 运行、构建、任务定义及工具；保留完整主项目树 |
| `<LOCAL_WORKSTATION_PATH> | **外部实际评分、动作质量、SONIC／PICO 采集运行时**；必须单独迁移 |
| `<LOCAL_WORKSTATION_PATH> | SONIC／控制链依赖；仅查看资产和部分 CPU 检查不等于完整采集环境 |
| `<LOCAL_WORKSTATION_PATH> | 修改前快照及清单；保留用于历史差分、回滚和验证 |
| `artifacts/task_expansion_20261121/` | 当前预览、12 张展示图、最终验证证据与日志 |

路径别名：`<LOCAL_WORKSTATION_PATH> 是指向 `<LOCAL_WORKSTATION_PATH> 的符号链接，`<LOCAL_WORKSTATION_PATH> 也指向相应 rootfs 下目录。**`robocasa-tools/configs/` 本身是真实目录**，通用配置别名目前是复制的普通文件，并非软链接。迁移工具要复制实际目标，不能只留下失效链接。

主项目没有本地 `.git` 仓库；不能把 `robocasa` 的 Git 状态当作本项目版本依据。

### 当前软件版本（实测参考，不是完整安装锁文件）

| 环境 | 已核对版本与依赖 |
|---|---|
| `.venv` | Python 3.11.16；MuJoCo 3.3.1、NumPy 2.2.5、usd-core 26.11、SciPy 1.15.3、Pillow 12.3.0 |
| `.blender-venv` | Python 3.11.16；bpy 4.2.0 |
| `.isaac-venv` | Python 3.11.15；Isaac Sim 5.1.0.0、MuJoCo 3.3.1、NumPy 1.26.0 |
| 离线 CAD 重建 | trimesh 5.2.1、coacd 1.0.14；缓存齐全时普通仿真不需要重新运行 CAD 分解 |

`.venv`／`.blender-venv` 指向本机 Conda `robocasa` 环境；`.isaac-venv` 指向 `sugar`。其中两个启用 system site packages。它们不能只复制目录就视为可移植安装；新机器需重建并验证环境，GPU 驱动及 Isaac 运行库另行核对。顶层 `requirements.txt`／`pyproject.toml` 不覆盖所有 Isaac、Blender 和外部控制依赖。

当前 XML 中仍有指向本项目 `assets_v3`、`shared_assets`、`textures_baked` 的绝对路径；交接时已检查现有引用均存在。USD、导出 JSON、验证脚本和外部工具也有本机绝对路径。保留原路径最容易复现；换路径需连同资源、Blender 贴图、元数据和工具常量一起重定位，然后重新验收。

## 7. 实际加载的任务、评分与覆盖配置

名称虽然含 `40`，当前 [tasks/catalog40.json](<LOCAL_WORKSTATION_PATH> 实际含 45 项。各场景另有 `task_design.json`、`task40_authoring.json`。

外部配置根：`<LOCAL_WORKSTATION_PATH>

| 当前文件 | 用途 |
|---|---|
| `g1_task_scoring_rubric_20261121_wide_flat_parts.json` | 当前 45 项、146 阶段规范；版本 `2026-11-21-wide-flat-parts-v1` |
| `g1_task_scoring_thresholds_20261121_wide_flat_parts.json` | 当前判定阈值 |
| `g1_motion_quality_tasks_20261121_wide_flat_parts.json` | 当前任务／阶段动作质量绑定 |
| `g1_motion_quality_20261121_wide_flat_parts.json` | 当前动作质量方案 |
| `humanoidbench_task_overrides.json` | 当前任务运行覆盖，包含源 SHA 绑定 |
| `g1_o06_chair_collision_20261121_compact_handles.json` | 最终办公室版本的 O06 椅子碰撞配置 |
| `g1_spatial_randomization.json` | 空间随机化配置；应保留并核查任务集合 |

评分公式：

```text
阶段预算 = 100 × d × k / Σ(d × k)
阶段质量 = 0.4 × F + 0.6 × B
阶段分数 = 阶段预算 × 完成标志 × 阶段质量 / 100
```

有效终止失败的正式成绩为 0，过程分另外保留；必需测量缺失、系统无效、尚无质量评定不能自动补成 0 或 100。动作质量的部分自动阈值尚属候选，严重禁碰力边界仍待专项标定，不能写成已经完成完整标定。

实际完整评测字段为 `benchmark_task_score`；`benchmark_40_task_score` 保留历史兼容含义。

办公室 O02／O05／O06／O08 的已审阅覆盖都已迁移到最终 office 源 SHA，运行时已验证 `applied`，O05 原会议桌目标／出生点保留。源 SHA 改变会使覆盖失效；必须先证明对应目标物理／网格未变，再用 `tools/migrate_office_drawer_gap_overrides_20261121.py` 迁移，不得仅修改哈希绕过绑定。

## 8. 构建、运行与接续工作入口

### 两种 Isaac 用法要区分

**双引擎**使用 MuJoCo 作为唯一物理状态和评分来源，Isaac 仅做 RTX 渲染；同步已求解 body 世界位姿，Isaac timeline 停止，不做第二次 PhysX 积分。

**原生 Isaac**入口独立运行 PhysX，用于查看和相应物理验证。目前该入口不接受 `--task`／`--robot`，也没有独立 PhysX R11 扫码评分器。

在原机器上的查看示例：

```bash
cd <LOCAL_WORKSTATION_PATH>
.venv/bin/python launch.py
.venv/bin/python -m humanoidbench view office --backend mujoco --robot --task O11
.venv/bin/python -m humanoidbench view retail --backend mujoco --robot --task R11
.venv/bin/python -m humanoidbench view factory --backend mujoco --robot --task I11
# 双引擎示例；单独启动，避免同时占用 GPU
OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -m humanoidbench view office --backend dual --robot --task O11
# 原生查看器示例
.isaac-venv/bin/python isaac_native_view.py retail --verify
```

外部实际采集链入口为 `run_g1_humanoidbench_teleop.sh`；可使用其 `HUMANOIDBENCH_ROOT`、`HUMANOIDBENCH_PYTHON` 和 SONIC 相关路径参数。迁移后先检查控制链和端口，再启动实际遥操作。评分面板支持 `--scoring-open-browser`。

### 作者配方

| 场景 | 当前相关脚本 |
|---|---|
| 办公室 | `tools/blender_pipeline/add_office_drawer_stapler_20261121.py` |
| 零售 | `tools/blender_pipeline/add_retail_barcode_task.py` |
| 工厂 | `tools/blender_pipeline/author_factory_wide_real_parts_20261121.py`；接收盒专项修正 `lower_factory_receiver_20261121.py` |
| CAD 缓存 | `tools/prepare_factory_ipd_parts_20261121.py` |
| 任务／规范生成 | `tools/extend_task_catalog_20261121.py`；含外部运行时路径 |
| 人类预览／完整 TXT | `tools/build_task_expansion_report.py` |

这些配方依赖现有主文件及其原始网格／保存的变换，不能从空场景独立生成原家具。普通迁移先保留已完成的主源与导出；不要按文件日期把所有历史脚本依次重放。

办公室当前导出顺序示例（仅在确实修改／重建资产时执行，会覆盖当前导出）：

```bash
cd <LOCAL_WORKSTATION_PATH>
.blender-venv/bin/python tools/extract_blender_looks.py
.blender-venv/bin/python tools/blender_pipeline/export_master.py office
.venv/bin/python tools/blender_pipeline/build_native.py office
.venv/bin/python tools/blender_pipeline/compile_volume_plush.py office
.venv/bin/python tools/blender_pipeline/attach_robot.py office
.venv/bin/python tools/restore_native_looks.py office
.venv/bin/python tools/build_dual_render.py office
```

必须保留 `export_master.py` 的 **`triangulate_meshes=True`**。本 chat 曾定位到：凹八边形柜口在 USD／RTX 中错误填面，视觉上像抽屉内仍有木板；显式三角化及三套 USD 的实际网格射线验证修复了这一问题。

`build_native.py` 已调用一次材质恢复；末尾显式恢复是本次实际使用的流程。`extract_blender_looks.py` 会读取全部四场景并改写全局 `source_looks.json`，不要让多个作者／导出进程并行覆盖它。GPU 渲染串行运行。

工厂 native 车轮 `frictionloss` 通过有扭矩封顶的被动角驱动近似，不要直接替换成量纲不同的 `PhysxJointAPI.jointFriction`。

完整导出和检查结束后才发布 scene 的 live-reload revision；不要在半成品期间通知查看器重载，也不要打断用户正在运行的其他场景。

## 9. 验证证据与范围

证据根：[artifacts/task_expansion_20261121](<LOCAL_WORKSTATION_PATH>

| 记录 | 证明内容 |
|---|---|
| `delivery_validation.json` | 当前源、导出、规则、证据与备份的最终验收，通过 |
| `report_validation.json` | 45 任务卡、12 展示图、52 本地引用均存在；146 阶段，通过 |
| `task_score_integration.json` | 45 项实际加载／评分／质量绑定，必需测量缺失 0；11 项办公室为最终重验，其余 34 项来源未变 |
| `office_compact_matching_handles_completion.json` | 当前办公室汇总及 9 项证据链接 |
| `office_o11_handle_stapler_revision.json` | 两拉手实际视觉／碰撞匹配、空孔、site、订书机 8 cm 内移及 reset |
| `office_drawer_force_validation.json` | 3 N 受控开合、撤力及 2250 步完整状态／接触力独立回放 |
| `office_drawer_sweep_geometry.json` | 抽屉全行程，显式包含父柜体的几何扫掠 |
| `office_drawer_reveal_validation.json` | 柜腔、侧隙、滑轨及真实开口 |
| `office_usd_cavity_parity.json` | authored／native／dual 各 18 条实际网格射线，共 54 条 |
| `office_g1_handle_pull_validation.json` | 实际 Dex3 受控拉动，细步长／生产步长及无手接触反例 |
| `office_o11_scoring_contacts.json` | O11 7 项受控接触评分检查 |
| `r11_scorer/evidence.json` | R11 正例及遮挡、朝向、距离、驻留、手持／reset 等反例 |
| `factory/physics_validation.json` | 42 件平放、深度比例、24 候选实际投放等 |
| `factory/receiver_seating_validation.json` | 盒底实际视觉表面贴板及四状态支撑 |
| `factory/cart_support_validation.json`、`cart_pushability.json`、`wheel_drive_schema_validation.json` | 原尺寸车支撑、可推动、原生轮驱动参数 |
| `left_parts_mapping_validation.json` | 左侧编号映射、候选数量、停用编号和当前模型 |
| `isaac_rtx_validation.json`、`isaac_final_evidence_validation.json` | 7 张最终 RTX 图、姿态映射及当前文件哈希 |
| `native_physx_smoke.json` | 办公室／工厂 5 s、零售 1 s 原生静置 |
| `native_drawer_manual_servo.json` | 原生查看器临时有界施力开合，恢复被动参数、未改写 USD |

“12 张展示图”包括 MuJoCo 与 Isaac 图；“7 张 RTX 图”是其中 GPU 验证集合，两个数字口径不同。

静置、受控夹具、几何判定反例和实际渲染均不能被表述为完整机器人自主任务成功率。原生手动开合的物理检查通过；独立 Kit 曾在清理阶段阻塞，证据中记录了仅结束本次自有进程的处理。

## 10. 冻结版本指纹

以下为交接时重新核对的 SHA256。换路径后仅改 XML 资源引用也会改变哈希，应记录新版本并重验，而不是伪造旧哈希。

| 文件 | SHA256 |
|---|---|
| `source/blender_master/reference_apartment.blend` | `9f1bbda6c1d44688afdcc95ba42f1e8110cb24b1bb94c9f184e1d791c0f945a2` |
| `source/blender_master/office.blend` | `140d4482ac4326a3d8a08130653b9674a347b05ab37198efecf5dd48e57daeeb` |
| `source/blender_master/retail.blend` | `b15f854072d14e8a48848240f660e64af5b9e95a034fa5fcc069d54d7453f7da` |
| `source/blender_master/factory.blend` | `6d92be76b5266c5a2ca0d75383091e146f2aaaeee68533700b1f1d471a2f4cb1` |
| `isaac_assets/office/native.usdc` | `b0973db42073a151b8bf37577b38cf9c983001919bcc984771f1800ea955f460` |
| `isaac_assets/office/dual_render.usdc` | `dfc047e9b6ea93355bf9e63aad368bd8698815f2fc8e44d147d98558a7934f2a` |
| `isaac_assets/retail/native.usdc` | `5a0b82ecf93a267dbbe74884998fdd544ed951be9ab883c990a0b671c0e62fc4` |
| `isaac_assets/retail/dual_render.usdc` | `9c114d6a2ec32f333cd0c9b7b7763a971aa28caad01919c7264fe95fb2df8b29` |
| `isaac_assets/factory/native.usdc` | `06680c2d614119407c3459ab2a288a7b8b9afaab4aff11ce45f429c43b72ff9a` |
| `isaac_assets/factory/dual_render.usdc` | `fb20afb94b8f26ac705aff38640f112bf46da4ef942a1caf127f3a8f4ef4d732` |
| 外部 rubric `g1_task_scoring_rubric_20261121_wide_flat_parts.json` | `3005cb3c52496d6ecd3c4db8d79f42290cb6685c938c08a8a4cd6239b826ed40` |
| 外部 thresholds `g1_task_scoring_thresholds_20261121_wide_flat_parts.json` | `649e7cec2af2167e9435607cce11a1325d8e167d2e0265ef6ac76e84a3060c2f` |
| 外部质量绑定 `g1_motion_quality_tasks_20261121_wide_flat_parts.json` | `2191bdee2e6fdbe471f4fb1feb2708f810b5045b105b7286d38a354d4e676b79` |

## 11. 备份与恢复依据

根目录：`<LOCAL_WORKSTATION_PATH>

| 快照目录 | 含义 |
|---|---|
| `task_expansion_20261121_before` | 本轮最初新增任务前的原场景／原 40 项规范基线 |
| `task_ids_left_parts_20261121_before` | 编号与左侧任务纠正前 |
| `deep_bins_wood_desk_20261121_before` | 木桌／深盒调整前 |
| `wide_flat_real_parts_20261121_before` | 宽浅盒及真实 CAD 调整前 |
| `receiver_support_drawer_gap_20261121_before` | 接收盒贴板、抽屉真实缝隙调整前 |
| `o11_large_handle_stapler_inward_20261121_before` | 大拉手及订书机内移前，用于 8 cm 位移历史对照 |
| `o11_compact_matching_handles_20261121_before` | 最后缩小双把手前；**5047 文件 SHA 验证、相对场景资源依赖完整** |

这些是“修改前”快照，不是最终版本发布包。最新场景在当前主项目。快照的 `BACKUP_MANIFEST.json` 给出原路径、备份相对路径和 SHA。

部分未变文件只在不可变快照之间硬链接；运行中的工作文件没有与快照硬链接。不要原地编辑备份；恢复时从快照复制到工作目录，再按对应版本重建和验证。历史验证会读取历史快照，若需要原样运行这些检查，要一起迁移对应备份。

## 12. 接续与迁移步骤

### 只迁移到新的 Project／chat

1. 把本 Markdown 和当前预览／任务 TXT 提供给接手方。
2. 告知实际工作根、外部运行时根，以及最新源 SHA；接手方先读当前文件，确认没有其他 chat 的后续修改。
3. 以本文件第 2 节的最终要求继续；本 chat 没有遗留尚需实现的资产变更。
4. 需要新改动时，从当前源建立新备份；不要重做已完成任务或把历史方案当待办。

### 迁移到新目录／机器

1. 复制完整主项目、实际外部 `robocasa-tools`、所需 SONIC／机器人依赖、许可／CAD 原文件和需要的备份；保留符号链接目标内容及可执行权限。
2. 为迁移副本生成并核对文件清单，重新建立 Python／Blender／Isaac 环境。不要把缓存、旧虚拟环境和用户其他仓库当成资产依赖盲目打包。
3. 处理 XML、USD、Blender 贴图、导出元数据、外部代码和验证脚本中的绝对路径。`HUMANOIDBENCH_ROOT` 可覆盖部分运行入口，但不能自动重定位全部历史脚本。
4. 先检查源与资源存在、模型可加载、任务数量与配置绑定，再做必要的 CPU 检查和逐场 GPU 检查。重新生成的文件产生新哈希后，必须重新获得相应证据。
5. 完成后才通知查看器重载；不要停止、删除或重载其他用户／其他 chat 的仿真进程。

保留原路径时的现有验收入口示例（会写出新的报告，迁移后需先确认脚本路径常量和备份存在）：

```bash
cd <LOCAL_WORKSTATION_PATH>
PYTHONPATH=<LOCAL_WORKSTATION_PATH> .venv/bin/python tools/validate_task_expansion_delivery.py
PYTHONPATH=<LOCAL_WORKSTATION_PATH> .venv/bin/python \
  <LOCAL_WORKSTATION_PATH> \
  --scenes office retail factory reference_apartment \
  --output artifacts/task_expansion_20261121/integration_after_migration.json
```

第二项检查需要安装好的 SONIC 参考资产，但不启动 SONIC、PICO、GUI 或 GPU，也不推进仿真。完整迁移应另行验证目标机器的真实图像、原生支撑、reset 和评分反例；本交接没有宣称已完成新机器／新路径可移植性验收。

### 已知容易误读的资料

- `<LOCAL_WORKSTATION_PATH> 的开头 O11 段仍有 26 cm／28 mm／74 mm 中间尺寸；当前资产、最终 completion 和本文件为 18 cm／20 mm／55 mm。
- `docs/DUAL_ENGINE.md` 等较早说明的“40 项验证”是历史口径，当前 45 项应查 `task_score_integration.json`。
- 历史 `deep_bins` IK／图片、旧源 SHA、失败渲染和 `large_handle` 报告可能仍留作追溯；以内容中的源 SHA 和当前 completion 为准。
- 本 chat 多次遭遇磁盘写满，曾截断 JSON／PNG。已重跑受影响检查并完成验收。迁移／重建应预留空间、采用临时文件后原子替换，并解析报告、核对哈希；不要删除用户 Git 临时包、原场景、备份或活动进程来腾空间。

## 13. 可直接发给新 Project 的接续提示

```text
请先阅读 PROJECT_MIGRATION_HANDOFF_20261121.md 和当前最终验收记录。
主项目 <LOCAL_WORKSTATION_PATH> <LOCAL_WORKSTATION_PATH>
当前工作已完成：四场景45任务、146阶段，新增O11/R11/I11-I13；不要重做或恢复历史方案。
O11是左墙木质打印机桌柜的右抽屉：左右同款180mm圆角U把手、20mm杆、55mm后方净空，订书机已内移80mm。
工厂左三类真实CAD对应I11-I13，任意同类件可成功；42件单层平放，6蓝色宽浅源盒，新增取放只用一辆接收车的一个贴板浅盒。
不要启用I14-I16，不要删除原I08/I09任务车；保留旧40项规则。
保持Blender、MuJoCo、Isaac导出及外部源SHA绑定一致；保留USD显式三角化。
请从当前文件核对后再开展我接下来给出的新要求；不要把受控夹具验证写成全身自主任务成功。
```
