# rc7 候选交付验收汇总

完成：六模型记录与最终工作脚本合入；模型支持表更新；三个场景归档授权下载/哈希记录合入；主 CLI 在无网络容器全新构建安装；入口、原始数据保护及源码边界检查通过。

| 模型 | 训练 | 重载/推理 | 证据 |
|---|---|---|---|
| Psi0 | 沿用已通过 50 步诊断 | 本轮 3 次 | validation/runtime/psi0-prior-training.json 与 psi0-xr1-summary.json |
| XR-1 | 沿用已通过 50 步诊断 | 本轮 3 次 | validation/runtime/xr1-prior-training.json 与 psi0-xr1-summary.json |
| pi0.5 | 本轮 1 次更新 | 独立重载、2 次 | validation/runtime/pi05-train 与 pi05-reload |
| GR00T | 本轮 1 次更新 | 独立重载、2 次 | validation/runtime/groot-train-v4 与 groot-reload-v2 |
| FastWAM | 本轮 1 次更新 | 独立重载、2 次 | validation/runtime/fastwam-train-v3 与 fastwam-reload |
| 小米 | 本轮 1 次更新 | 独立重载、2 次 | validation/runtime/xiaomi-train-v4 与 xiaomi-reload |

StarVLA、OpenWAM 按要求不验证。所有模型结果是入口可运行的最小诊断，不是正式性能成绩。新增 native 工作脚本核对实际执行哈希，外部参数化启动器单独完成 CPU dry-run；本轮不额外重复 GPU 更新。

场景下载是固定私有 revision 下的授权访问，三包全部通过完整 SHA256；未在这次封包阶段重新跑场景或闭环。旧 full40 包因办公椅方案调整默认禁止下载。相关下载收据是历史成功证据，不是公开分发许可。

原 rc6 封存包哈希保持不变。候选不含权重、原始数据、场景载荷或凭据。封存归档 SHA256 和解包检查结果由候选外 PACKAGE.json 给出。

按用户要求暂缓：办公椅授权/拆包与本地装配、其余许可收尾。公开访问验收待用户手动发布。因此该包是已完成技术收尾的本地审阅候选，不是已满足全部公开发布条件的正式版本。
