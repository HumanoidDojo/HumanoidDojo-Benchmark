> rc7 更新：运行与场景下载入口及最新状态以 README、RUNTIME-ACCEPTANCE.md 和 release/STATUS.json 为准。下方保留此前阶段的准备记录。

# Psi0 训练准备：rc6

此流程准备源码、依赖和训练输入，不执行训练。将示例路径替换为实际绝对路径；输出放在仓库外的新 workspace，不写原 Dataset、场景或初态目录。

## 1. 获取固定源码

按根 README 安装 CLI，然后执行：

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo training-source fetch --output /absolute/workspace/psi0-source
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo training-source verify --output /absolute/workspace/psi0-source
```

固定 commit 为 `4f3720d45e102b36d7c3e9465ab8062274170518`。流式读取上游归档，只保存清单内 1,036 个文件，再加入 8 个覆盖文件。不保存归档内无关资产或权重。本轮传输 122,298,396 字节，保存的每个文件均验证 SHA256。失败时保留 failed 回执，部分目录不能作为完成资源。

## 2. 构建三个依赖

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo training-deps fetch --output /absolute/workspace/build-inputs
docker --context default pull python@sha256:6336fe3c7208be86d29f1fda369fd348790ecf7bdc7359f9b1cdb4eea53052a7
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo training-deps build --inputs /absolute/workspace/build-inputs --output /absolute/workspace/built-dependencies
```

8 个下载输入约 8.4 MB，编译镜像另需空间。构建执行时断网，无 GPU，输入只读。完整说明见 `portable/psi0/dependency-build/README.md`。新 wheel 哈希不同于历史包，不能沿用旧 GPU 运行收据。

## 3. 检查完整依赖下载条件

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo training-wheelhouse --built-wheels /absolute/workspace/built-dependencies/wheels --output /absolute/workspace/gpu-bundle --check-only
```

只有去掉 `--check-only` 才会获取完整 wheelhouse，约 3.82 GB。镜像、基础资源和训练输出另外计空间。本轮未执行完整下载。

## 4. 检查真实训练输入

```bash
/absolute/workspace/cli-env/bin/python -I -B -m humanoiddojo.cli --repo /absolute/HumanoidDojo training-preflight --sources /absolute/workspace/psi0-source --view /absolute/workspace/converted-view --built-wheels /absolute/workspace/built-dependencies/wheels --steps 50
```

此例验证已有源码与数据，退出码 2 会列出仍缺的完整 wheelhouse、foundation 和 CLIP，不去本机缓存补齐。可显式增加 `--wheelhouse`、`--foundation`、`--clip`。基础资源身份见 `portable/psi0/weights/manifest.json`；不涉及发布你们训练得到的权重。

全部文件通过也仅表示输入身份检查通过，`launch_ready` 保持 false。正式 40,000 步配方要求 50 条 episode，单样本只用于 smoke 输入检查。

源码没有被自动写入仓库。后续需在新运行包内绑定这个源码子集、完整 wheelhouse 和基础资源，完成兼容性验收，再启用训练。当前 train/infer/eval/score 均明确拒绝启动，不应直接运行历史底层脚本绕过状态。
