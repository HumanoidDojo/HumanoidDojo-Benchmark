# XR-1 / H01-01: 741 场景的单轮复现

此入口固定 Apartment **H01 抱起桌面纸箱 / 初态01**，使用正式 **checkpoint-40000**、741 Figure Dojo 外观资产和 Isaac Sim 5.1 PathTracing 渲染。MuJoCo 3.3.1 负责物理，Isaac 不推进 PhysX。入口运行一轮，成功或达到180秒计分期限即结束，并停止模型与渲染进程。全部50Hz积分状态和策略请求保存在工作目录。

它是一个可核验的具体样例，不代表H01总体成功率，也不启用其他任务。RTX/GPU数值可能造成轨迹和完成时间差异。

## 环境

已验证硬件为单张RTX 4090。需要Linux x86_64、可用的NVIDIA驱动、Docker与NVIDIA Container Toolkit。代码、下载文件和工作目录分开。下文的路径请替换为你自己的绝对路径。

在此目录构建两个隔离镜像：

```bash
docker build -f Dockerfile.sim -t humanoiddojo-xr1-h01-sim:741-v1 .
docker build -f Dockerfile.policy -t humanoiddojo-xr1-h01-policy:741-v1 .
```

另建Python 3.11环境用于Isaac渲染。安装要求见[NVIDIA 5.1文档](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)：

```bash
python3.11 -m venv /absolute/isaac-env
/absolute/isaac-env/bin/python -m pip install --upgrade pip
/absolute/isaac-env/bin/python -m pip install 'isaacsim[all,extscache]==5.1.0.0' --extra-index-url https://pypi.nvidia.com
/absolute/isaac-env/bin/python -m pip install mujoco==3.3.1 numpy==1.26.0 pillow==11.3.0
```

启动器设置`OMNI_KIT_ACCEPT_EULA=YES`启动Isaac。应使用完成安装的虚拟环境Python路径，不能把该路径解析为基础Python后再传入。

## 下载与安装

`release.json`固定场景包及SONIC控制器快照的revision、大小与SHA256，并记录正式checkpoint三份文件的大小与SHA256。场景包仅保留资源，不包含运行算法代码或模型权重；install.py 会验证资源并从当前 Git 仓库组装运行代码。场景仓库维持现有可见性；私有仓库需要具有读取权限的token文件。不要把token加入Git或命令行参数值。

```bash
python3 -I -B fetch.py --output /absolute/downloads/xr1-h01 --token-file /absolute/private/hf-token
python3 -I -B install.py --archive /absolute/downloads/xr1-h01/xr1-h01-741-v1-assets.tar.gz --workspace /absolute/workspaces/xr1-h01
```

安装目录必须不存在，且位于Git检出目录之外。安装器先验证归档与每个文件，再安装代码模板并替换工作目录前缀。USD引用均在包内相对解析。SONIC的两个ONNX文件直接从NVIDIA官方仓库的固定commit下载；清单保留官方URL与哈希，安装器独立校验后复制。XR-1正式权重遵循项目不分发XR-1 checkpoint的约定，由使用者向权重所有者取得，单独放置；不要用checkpoint-50替代。

## 正式策略权重

取得 Apartment H01–H10、50 Hz 的 `checkpoint-40000` 后，保留以下目录结构：

```text
/absolute/models/xr1-h01/
  data_features.json
  pretrained_model/
    config.json
    model.safetensors
```

对应训练运行标识和全部校验值见`release.json`的`checkpoint`。`model.safetensors`须为8,283,537,508字节，SHA256为`156ebc648f7eab90ac0dc45d3b0e0a0a0f79fa0b7daf2c37a24069cff8b79d55`。下载器不会把诊断权重或基础权重作为替代；未取得此权重时不能完成策略推理。

## 单轮运行

```bash
python3 -I -B run.py \
  --workspace /absolute/workspaces/xr1-h01 \
  --checkpoint /absolute/models/xr1-h01 \
  --isaac-python /absolute/isaac-env/bin/python
```

可加`--preflight-only`只验证初始化，不加载XR-1或执行动作。每次推理前均重新执行2秒站稳，并核对与741保存起点的qpos/qvel和模型字段一致性；物理参数修改后调用`mj_setConst`。checkpoint三个文件均逐文件校验，拒绝checkpoint-50或其他权重。

默认使用上述两个镜像。`--policy-image`、`--sim-image`可指定已验证的镜像ID。没有NVIDIA Container Toolkit的既有部署，可显式传`--driver-bundle /absolute/driver-snapshot`使用项目已有驱动快照适配器；不要指向任意未验证目录。

## 结果

`<workspace>/latest-run.json`给出最近运行路径。该运行目录下：

- `result.json`：功能结果、初态检查和进程退出状态。
- `simulation/outcome.json`：统一H01物理评分结果。
- `simulation/trajectory/states.npz`及`scene.mjb`：完整50Hz状态，可供离线回放。
- `simulation/trajectory/policy-requests.npz`：状态、动作、种子与时序。
- `simulation/first-isaac-observation.png`：实际首帧模型输入。
- `renderer.log`、`policy.log`、`simulation.log`：诊断日志。

`SUCCESS`要求位置、机器人控制和稳定条件同时满足。运行器正常完成时失败结果仍会被保存；检查`result.json`中的`result.status`，不要仅根据进程退出码宣称成功。

场景来源、初态、固定相机、采样与物理参数继承741验证版本。模型与数据的既有许可、来源说明继续适用；此入口不改变旧full40资源的下载状态或远端仓库可见性。

`outcome.json`的`checkpoint_sha256`沿用741的整组训练资源标识，包含历史支持文件；模型权重本身的SHA256以`release.json`的`model.safetensors`条目为准，启动前实际校验三份checkpoint文件。

## 配置位置

GitHub 的 `config-template/` 保存运行配置、H01资产及任务编号映射、checkpoint来源说明和 `reference_apartment.json` 渲染参数。安装器先验证场景包，再用这些版本控制的配置覆盖包内参考副本，最后替换工作目录路径。修改配置后需要安装到新的工作目录重新验证；成功记录仅适用于发布配置。

关键值：master seed `20261201`（派生策略seed `6439225613001754760`），50 Hz控制、500 Hz物理、2秒站稳、640×480输入、相机俯角50°、垂直FOV70°；PathTracing 4 spp、OptiX降噪、ISO64、f/5、1/50秒，关闭自动曝光与景深。profile的1440×900为归档展示设置，策略输入使用运行代码明确建立的640×480渲染产品。

控制器不是XR-1任务策略：`model_encoder.onnx`（50.1 MB）在本流程生成2秒站稳阶段的动作编码；`model_decoder.onnx`（40.9 MB）结合动作编码和本体状态生成29个身体关节目标。手部14个目标由独立伺服执行。这两份控制器仅提供官方下载链接，不在本项目资源版本中分发；XR-1 checkpoint不上传。

## 本次验证

此前从Hugging Face固定版本重新下载场景及两份SONIC文件，在新的工作目录安装，并使用上述Dockerfile新构建镜像、本机已有正式XR-1 checkpoint执行H01/01：结果`SUCCESS`，计分时间37.23秒；初态qpos/qvel最大误差0，物理模型字段无差异，未启用抓取辅助，所有工作进程已停止。Isaac Sim使用已安装的5.1.0.0环境，本轮没有重新安装Isaac。详见`validation.json`。

官方下载：[NVIDIA GEAR-SONIC](https://huggingface.co/nvidia/GEAR-SONIC)。本入口固定使用下列已校验版本：

- [model_decoder.onnx](https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/model_decoder.onnx)
- [model_encoder.onnx](https://huggingface.co/nvidia/GEAR-SONIC/resolve/6733128a3d8a523b1418b06bca3cdf61c8b0987f/model_encoder.onnx)

改为官方来源后，文件大小和SHA256保持相同；此前闭环验证仍对应同一权重内容。私有仓库最新版本已移除控制器副本，历史提交未重写。

## MuJoCo 离线视频回放

仓库中的 `runtime-template/runtime/xr1-741/deployment/mujoco_replay.py` 直接读取某次运行的 `scene.mjb` 和 `states.npz`，恢复状态后调用 `mj_forward`，不会推进物理或调用策略。可用当前 Git 检出中的脚本重放已有运行，无需重跑推理或重新下载 HF 场景包。

当前默认值来自另一台电脑的 MuJoCo 数采预览参数检查记录（2026-12-07），已应用到离线回放：

| 项目 | 默认行为 |
| --- | --- |
| 近/远裁剪 | 每次 `update_scene` 后直接覆盖 GL 相机为 **0.01 m / 1000 m**；同步缩放视锥，保持原 FOV 和宽高比 |
| 背面剔除 | 关闭；阴影保持开启 |
| 渲染设备 | EGL，检查 `GL_VENDOR` 必须为 NVIDIA；检测到 Mesa/llvmpipe 即报错，不静默回退 |
| 头部视角 | 按 `guobench_ego` 名称查找，不假定 camera 0 是头部；缺少该相机则报错 |
| 相机姿态 | 继承录制模型；本入口 H01 的70°垂直FOV、向下50°不变，不改成对方数采预览的53.13°/6.84° |
| 单视角 / 视频尺寸 | 640×480；外部与头部拼接1280×480 |
| 阴影分辨率 / 抗锯齿 | 4096 / 4 |
| 灯光 / 材质 / 物理资产 | 保留录制模型，不替换为Isaac USD资产 |
| 帧率 | 默认20 fps；选取最近的录制状态并保留终态，不插值；可用 `--fps` 指定兼容输出频率 |
| 输出 | `--video` 输出H.264 MP4；保留原RGB24 stdout接口。对方JPEG网络预览传输不用于离线视频 |

在已有 MuJoCo 3.3.1、NumPy、Pillow、PyOpenGL 和 `ffmpeg` 的环境中，从本目录执行：

```bash
/absolute/replay-env/bin/python -I -B \
  runtime-template/runtime/xr1-741/deployment/mujoco_replay.py \
  --input /absolute/workspaces/xr1-h01/runs/RUN_ID/simulation/trajectory \
  --output /absolute/replay-output --video
```

脚本在导入 MuJoCo / PyOpenGL 前设置 EGL。必须能访问NVIDIA的EGL图形库；若系统混有多个EGL供应商，可按本机实际位置设置 `__EGL_VENDOR_LIBRARY_FILENAMES` 指向 NVIDIA 的 vendor JSON。不能只设置 `MUJOCO_GL=egl` 就认定已启用硬件渲染，也不要固定复制另一台电脑的驱动版本。

Docker 用户需安装 NVIDIA Container Toolkit，并向容器开放图形能力；普通只含 CUDA/计算库的旧 `--driver-bundle` 不足以支持此次回放。示例仍使用本目录构建的 sim 镜像：

```bash
mkdir -p /absolute/replay-output
docker run --rm --gpus all \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
  -e MUJOCO_GL=egl -e PYOPENGL_PLATFORM=egl \
  --mount type=bind,src=/absolute/workspaces/xr1-h01/runs/RUN_ID,dst=/input,readonly \
  --mount type=bind,src=/absolute/replay-output,dst=/output \
  --mount type=bind,src=/absolute/HumanoidDojo-Benchmark/portable/xr1_h01/runtime-template/runtime/xr1-741/deployment/mujoco_replay.py,dst=/replay.py,readonly \
  humanoiddojo-xr1-h01-sim:741-v1 python -I -B /replay.py --video
```

输出包括 `xr1-h01.mp4`、`replay-render.json` 和关键帧PNG。JSON记录实际OpenGL设备、最终裁剪面、渲染开关、相机姿态、源文件SHA256、状态索引和终态覆盖情况。20 fps取样可能交替选取间隔40/60 ms的50 Hz状态；末帧补齐使视频时长略长于轨迹跨度。原始RGB24流的外部编码器也必须同步改为20 fps（或匹配显式 `--fps`），否则播放速度会错误。

近裁剪更新解决已验证的箱面裁掉问题，但不保证消除阶梯阴影；MJB中的旧瓶体也不会因此变成新版Isaac瓶体。已有成功回合的物理结果没有因离线视频设置而改变。

运行不依赖GPU的回放契约检查：

```bash
/absolute/replay-env/bin/python -I -B test_mujoco_replay.py
```

本次仓库代码验证：RTX 4090 宿主机EGL，完整H01轨迹输出445帧、20 fps、22.25秒，终态保留；实际Mesa负例被拒绝，RGB24输出接口验证通过。测试未运行策略。详见 [`replay-validation.json`](replay-validation.json)。Docker命令给出部署方式，本机未配置NVIDIA Container Toolkit，因此本次没有实测该容器启动方式。
