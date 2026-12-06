> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 编号迁移协议

公开版本 `user-reordered-20261128-v2`；原运行命名空间 `runtime-full40-20261203-snapshot`。后者是本候选包为原快照定义的标识，绑定其 rubric 与资产清单哈希，不冒充上游版本标签。

冻结映射：`manifests/task-numbering.json`。公开目录：`public/tasks.json`。原物体 ID、barcode（例如 HB-R11-20261121）、关节/几何名称、自由文本证据、模型内部 task_index、episode ID、case ID、原始 payload 路径都不是可全局替换的任务编号。源数据与源场景保持原样，由公开索引指向它们。

## 数据入口

把 `dataset.input.jsonl` 放入独立输出目录，再执行 `./isolated.sh data <输出目录>`。输出 `dataset.public.jsonl`，不重写 parquet/视频/动作，也不重新划分数据。

```json
{"numbering_version":"runtime-full40-20261203-snapshot","task_id":"R08","episode_id":"原始全局唯一episode身份","split":"train","task_index":17,"files":[{"path":"原数据目录/R08/episode.parquet","sha256":"原始真实哈希"}]}
```

转换后公开 task_id=R01，附带 runtime_task_id=R08 和原编号元信息。episode_id、split、task_index、files、prompt 逐值保留。split 必须明确为 train/val/test/unassigned，未定义划分使用 unassigned；程序不替用户发明划分。已带公开版本的条目验证后保持不变，避免二次迁移。重复 episode_id、未知版本或任务会失败；旧编号更早于本快照时必须先按相应历史版本解析。

`public/data-catalog.json` 的 40 项绑定来自已有 Dataset.v3 审计记录，保留其清单哈希、时间和原计数；它不是本次新下载的全量数据，也不证明历史审计计数等于最新数据量。`public/recipes/` 将已有模型组的任务顺序映射为公开 ID，但不重排模型内部数组或任务索引。专项 S/dex/gripper/真机任务不在 full40 编号范围内。

## 场景入口

把 `scene-request.json` 放入独立输出目录，执行 `./isolated.sh scene <输出目录>`：

```json
{"numbering_version":"user-reordered-20261128-v2","task_ids":["R01","H04"],"trial_indices":[0,19],"materialize":false}
```

输出 `scenes-resolved.json`：公开 R01 解析到原 R08，公开 H04 解析到原 H07；分别给出压缩包 member、model SHA-256、初态路径/哈希、source_case_id、master_seed 与 episode_seed。

`materialize: true` 会从原压缩包流式提取选中的 MJB 到输出目录 `scene-assets/<公开ID>/`，复制选中的初态及原任务定义。`binding.json` 写明两套编号；`source-task.json` 与 `initial-XX.source.json` 保持原编号，npz 和 MJB 字节不变。已有 scene-assets 时拒绝覆盖，应使用新的输出目录。MJB 展开每任务约数百 MB，完整 40 项约 14.84 GB。

这个入口完成真实场景资源选择/提取；它不启动策略、渲染器或机器人控制。原 scene/task 内容必须用运行 ID 交给原 observer；`binding.json` 的公开 ID 供外部接口和展示使用。

## 评分入口

`observations.jsonl` 每行必须包含编号版本，执行 `./isolated.sh score <输出目录>`。输入既可声明公开版本，也可明确声明冻结的运行版本。缺少版本会报错，而不是根据同名 ID 猜测。

```json
{"episode_id":"synthetic-scan","numbering_version":"user-reordered-20261128-v2","task_id":"R01","start_sim_time":0,"observations":[{"sim_time":1,"valid":true,"phases":{"R01-01":{"complete":true}},"terminal":true,"constraints_ok":true}]}
```

以上仅为合成接口样例，真实 complete/terminal/constraints 必须来自物理 observer。输入顶层 phases 和 phase_quality 字典键显式转为运行阶段 ID；其他证据与物体名保留原始语义。跨任务阶段或未知阶段会报错。

输出 `scores.jsonl` 的 `snapshot` 是公开结果：新任务/阶段 ID、名称、难度、状态与分数。`runtime_evidence` 保存原命名空间和完整原评分器 snapshot，包含阈值、原始证据、物体名、事件及规则文本。它明确属于运行命名空间，不当作公开任务编号解析。旧消费者若依赖 snapshot 的完整诊断结构，应改读 runtime_evidence.snapshot。

同一份物理观测经过映射后仍调用原 TaskScorer，评分版本不变。新难度仅用于展示/分组；不重算阶段 d/k 或预算。来源图鉴的规则说明不是当前评分政策，禁止整体替换源 rubric 或加载旧计算器。

## 验收与版本

`verify-numbering` 从图鉴独立映射对照 40 任务、129 阶段，检查 800 初态的 case/seed/hash；对每任务六类合成观测比较原评分器直调与公开接口调用的完整运行结果。数据测试覆盖三种 split 及 task_index/文件路径保留、幂等迁移和错误版本拒绝。

`verify-scenes` 逐项验证完整归档，按公开编号解析绑定并检查对应 MJB，加载 40 模型，检查 800 状态数组并对每任务首初态执行 mj_forward。它不是完整策略成功率验收。

`manifests/package-files.json` 封存本版文件；`evidence/previous-seal.json` 保存上一版清单及其哈希，用于证明原源码、物理资源、wheel 和归档训练配方没有被编号迁移改写。校验清单是完整性证据，不是第三方签名。
