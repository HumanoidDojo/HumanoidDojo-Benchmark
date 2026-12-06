# 下载真实样本并独立转换为 Psi0 视图

此为 rc5 当前操作说明。无需 GPU、模型源码和基础权重；旧 portable/psi0/run.py 与 bootstrap.py 是训练共用入口，本流程使用新的 portable/psi0/cpu/ 入口。

先按根 README 安装 rc5 CLI。以下变量均需改为你自己的绝对路径，DOJO_WORK 必须位于仓库外，下载和转换子目录必须尚不存在。

```bash
DOJO_REPO="$PWD"
DOJO_WORK=/srv/dojo-work
DOJO_CLI=/tmp/dojo-rc5-env/bin/humanoiddojo

docker --context default pull python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

"$DOJO_CLI" --repo "$DOJO_REPO" conversion-deps download --output "$DOJO_WORK/cpu-deps-001"
"$DOJO_CLI" --repo "$DOJO_REPO" conversion-deps verify --output "$DOJO_WORK/cpu-deps-001"

# 有授权时显式给出凭据文件；不要在命令中填写 token 内容。
"$DOJO_CLI" --repo "$DOJO_REPO" data download --bundle h01-episode0 --output "$DOJO_WORK/sample-001" --token-file /path/to/private/token-file
"$DOJO_CLI" --repo "$DOJO_REPO" data verify --bundle h01-episode0 --output "$DOJO_WORK/sample-001"

"$DOJO_CLI" --repo "$DOJO_REPO" convert --model psi0   --source "$DOJO_WORK/sample-001/dataset/Humanoid-Main%20/Apartment/H01/30hz"   --dependencies "$DOJO_WORK/cpu-deps-001"   --output "$DOJO_WORK/converted-001"   --task-id H01 --numbering-version user-reordered-20261128-v2 --episodes 0
```

`Humanoid-Main%20` 是下载器对原目录末尾空格的可逆编码，文件内容未修改。匿名访问若已可用，可省略 `--token-file`；本候选未宣称匿名验收通过。

依赖仅为 NumPy 2.2.5、PyArrow 25.0.1、PyAV 16.0.1 的 CPython 3.12 Linux x86_64 wheels，共 106,787,562 字节。固定 URL、大小、SHA256 和 PyPI 元信息来源见 [依赖清单](../portable/psi0/cpu/dependencies.json)。使用原哈希版本，不升级替代、不查询宿主 pip 缓存。第三方使用条件继续适用；从上游取得不代表全部资源已经完成分发审阅。

下载与转换分两阶段：下载阶段需要网络；转换容器设置 `--network=none`、只读根文件系统、只读仓库/数据/依赖挂载、独立输出、无 GPU 和临时 Python 包目录。依赖缺失、哈希不符、输出重叠或目标已存在均明确失败。

成功输出：`converted-001/view/` 为训练视图；`converted-001/conversion.json` 为转换与环境报告。报告记录输入哈希、所选 episode、帧数、字段合同、依赖来源和实现哈希。原视频按字节复制；原数据不改写。

本轮实际验证：H01 episode 0，702 帧，43 维状态 / 78 维动作。转换算法与 rc3/rc4 保持相同字节，本轮改动是将 CPU 转换与训练源码校验解耦。其余任务保留接口约束，未在本轮逐一真实运行；不得将单任务诊断扩展为全部任务训练或任务成功。
