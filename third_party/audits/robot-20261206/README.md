# HumanoidDojo 机器人许可补充材料

本轮已核对 6 个固定上游版本，补存对应许可原文，并从三个实际交付归档中读取 99 个文件验证身份：97 个与固定上游 Git blob 相符，2 个 Wuji MJCF 为已记录颜色修改。没有下载模型权重、重训、修改场景、发布或改动已封存候选。

## 已补齐的材料

| 组件 | 固定版本中的许可 | 本轮结果 |
|---|---|
| Unitree ROS / G1-Dex3 | BSD-3-Clause | 许可 SHA256 与原来源记录一致；部分原始网格及同内容副本已直接对上游固定树核验。 |
| Unitree MuJoCo | BSD-3-Clause | 找回旧记录引用的 LICENSE.Unitree 原文，SHA256 完全一致。 |
| AMO | Apache-2.0 | 找回 LICENSE.AMO 原文，SHA256 完全一致；另附 Apache-2.0 完整条款，保留项目署名及已有修改记录。 |
| robosuite_models | MIT，另保留原附注 | 归档该仓库自己的许可，不用 robosuite 主仓库的另一份版权声明替代。仅 3 个实际交付文件通过本轮对应核验，其他源清单条目未在目标路径找到，不视为全部模型资产已覆盖。 |
| DexTaG | MIT | 两个五指手包中的许可与上游一致；触觉布局、映射、URDF 已按固定版本验证。 |
| Wuji description | MIT | 补上该上游的独立许可；左右手 XML 与固定上游相比各有 42 处 rgba 颜色修改，结构和其他属性在解析比较中一致，已保留 diff。 |

各文件原文、版本、URL、SHA256 见 resources/robot-license-sources.json。模型基础权重及控制权重均不在补充包中。

## 使用与剩余范围

这补齐的是来源清单中的许可文件与本轮选定文件身份，不能把 6 份仓库许可扩大到全场景，或据此声明全部机器人派生网格和合并 USD 已完成来源审查。

原来源清单中 53 条参考未匹配到交付内容/目标路径，其中包含未随包保留的上游材料。它们不等于 53 个运行缺失，不需要盲目补回。详细状态见 resources/robot-file-bindings.json。

后续仅在新的候选副本中整合本 supplement/：保留第三方许可和署名；对实际改动的 AMO 派生文件核对是否已有显著修改声明，若缺少需在新候选补充后验证。仅有旁列修改说明不能替代该许可证对修改文件的全部要求。整合会改变候选清单，必须重新封存。冻结 rc2 及原场景包保持不变。

本轮没有关闭办公椅授权、其他物体/纹理来源链、场景上传与发布条件。

## 验证记录

- 所有下载材料均对固定 Git 树中的 blob 校验，不使用上游 main 替代登记版本。
- 99 个交付文件从实际归档读取，并核验交付 SHA256 与上游 Git blob。
- 两个 Wuji XML 已进行逐项差异及去除 rgba 后的结构一致性校验。
- 冻结候选 release/FILES.json SHA256 保持 509879b00404bc0e37770fb4ee22132a1a73772665eab7073d99d1f56124c1d2。

官方许可入口：
- [unitree_ros 固定版本许可](https://raw.githubusercontent.com/unitreerobotics/unitree_ros/7d6075f7f58588b189b940130e3edab3c839b2df/LICENSE)
- [amo 固定版本许可](https://raw.githubusercontent.com/OpenTeleVision/AMO/34caaf943660e6f9420e35f64e86dd56fb51dd0e/LICENSE)
- [unitree_mujoco 固定版本许可](https://raw.githubusercontent.com/unitreerobotics/unitree_mujoco/4134cb5dc7ff1ba7f484deda48b5274b58694519/LICENSE)
- [robosuite_models 固定版本许可](https://raw.githubusercontent.com/ARISE-Initiative/robosuite_models/2d63a6b4319bda772420daf10594ce0de5bd793d/LICENSE)
- [dextag 固定版本许可](https://raw.githubusercontent.com/UMass-Embodied-AGI/DexTaG/b4f5fd0f443969c02c1d6cde86de09c487d163b2/LICENSE)
- [wuji 固定版本许可](https://raw.githubusercontent.com/wuji-technology/wuji-description/ffeb47f18545e135abba4386ff745c940cb8ce28/LICENSE)
- [Apache-2.0 完整条款](https://www.apache.org/licenses/LICENSE-2.0.txt)
