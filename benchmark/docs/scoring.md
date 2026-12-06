> rc4 归档资料：下文保留父候选的操作与验收描述，不表示本方法目录具备相同运行能力。请先阅读[当前范围](../../docs/CURRENT-SCOPE.md)；以根 README 的入口说明为准。

# 评分规则与公开编号入口

评分版本保持 `phase-completion-v1-20261203`，源文件位于 `sources/scoring/robocasa-tools/`，原运行编号保持不变。公开编号采用 `user-reordered-20261128-v2`，由 `tools/task_registry.py` 在边界转换。

- 阶段完成得预算满分；确认未完成为 0；未知为 null，不能补 0。
- 成功要求执行有效、回合结束、阶段全部完成、终态/约束通过且无终止故障。
- 有效失败保留末次阶段过程分；系统无效或未能形成正式成绩时保留 null。
- 质量指标和可恢复事件只诊断，不给正式分乘质量系数，不按重抓次数扣分。

使用 `./isolated.sh score <独立输出目录>` 读取该目录的 `observations.jsonl`，生成 `scores.jsonl`。输入必须写明编号版本；详细 JSON 示例和输出结构见 [编号协议](numbering.md)。原始物理 observer 必须根据映射后的运行 ID 选择场景/规则。这个入口不从缺失物理证据中推断成功。

公开结果 snapshot 使用图鉴任务/阶段编号；runtime_evidence.snapshot 是原编号下完整评分器证据。新 R01（扫码）的输入阶段 R01-01 会转为原 R08-01；输出再回到 R01-01。物体名、条码、内部阈值键和自由文本不做字符串替换。

当前 rubric 文件 SHA-256 为 `9802333a14af17efffa3f15d6fa0a5869c708e1e98160381f5a15dfa13bf090a`，原始规则与源码校验保持不变。来源图鉴保留作编号/图片证据，其旧质量加权、失败归零和重抓扣分机制未接入。名称/终态文字差异保存在 public/label-rule-differences.json，物理判据继续使用当前源码。
