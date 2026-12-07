# 第三方材料

本补充包保持 HumanoidDojo 的原运行组件与来源记录，不对第三方模型、控制权重、场景、纹理或模拟器重新授权。

- MuJoCo、NumPy、SciPy、Pillow、ONNX Runtime、USD等安装版本与wheel哈希见 `runtime/requirements.lock` 和 `runtime/wheels.json`；各发行包许可证保留在发行材料中。
- SONIC编码器/解码器、G1/Dex3模型及适配源码见 `runtime_assets/sonic`、`runtime_assets/tools` 和 `runtime/guobench/vendor/boxlift/tools`。实际调用的权重必须按来源清单核对。
- 四大场景的MJCF、USD、纹理与派生资产见 `runtime_assets/humanoidbench`、`figure_dojo`；已有许可证材料保留在原目录。原物理包逐文件身份见 `resources/scene-files.json`。
- Isaac Sim 5.1 的安装材料另行提供，以 NVIDIA 对应条款为准，不能因为本项目开源就视为可任意再分发。
- 原路径迁移与源文件哈希见交付的来源/迁移记录；迁移只在下载副本进行。

本包用于可审查的技术交付。代码、权重、纹理与场景的公开分发范围仍需在最终发布整理项逐项确认；没有明确授权的材料不能从“已经运行成功”推导出“可以公开再分发”。

OptiX降噪权重来自 NVIDIA 官方 `libnvidia-gl-570` 570.211.01-0ubuntu1 amd64 包，包及文件哈希和获取URL见 `runtime/driver-data/source.json`，许可证原文保留于同目录 COPYRIGHT。只在独立镜像安装该权重，不在宿主安装或升级驱动。
