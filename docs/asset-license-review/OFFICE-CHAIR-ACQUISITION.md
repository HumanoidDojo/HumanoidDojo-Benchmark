# Wilkhahn AT 办公椅：厂商获取与许可确认

状态：公开再分发许可待确认；外部依赖装配流程尚未验收。此说明不是厂商许可，不表示“自行下载即可无条件使用”。

HumanoidDojo 拟将 Wilkhahn AT / range 187 办公椅改为由用户自行取得的外部依赖。项目不以自己的 MIT 许可证重新授权厂商 CAD 或派生模型。

## 获取方式

1. 查看 [Wilkhahn 官方 AT 产品页](https://www.wilkhahn.com/en-us/products/task-chairs-office-chairs/at/) 的 Downloads → CAD-Data / Revit。
2. 核对厂商条款及适用于本人/机构的授权，确认允许科研仿真、格式转换与本地使用后，自行获取 `Wilkhahn-187-AT-task-chair-3DS.zip`。不通过 HumanoidDojo 镜像下载。
3. 将文件放在仓库外的个人 workspace，例如 `workspace/external-assets/wilkhahn-at/`，勿提交到 Git、Hugging Face、公开镜像或预装容器。
4. 参考包 SHA256 为 `319267a5588d15ba30a6a8a1b75ae1af94675a8336ef7e5ddad3b906154d1262`。哈希只用于身份核对，不代表授予使用权；不匹配时应停止，不得自动接受新版本。
5. 等待对应版本的本地转换、装配及验收入口。当前未交付已验证的去椅场景包/重建流程，不能仅凭这份说明启动完整办公场景。

## 下载与运行限制

现有 `scenes/20261206/full40-render-control-without-weights-20261206.tar.gz` 是历史候选，仍包含厂商 CAD 和可能嵌入的派生几何；它不是去椅版。不要将该旧归档作为新分发方案的公开下载包。新增说明不会删除已经上传的文件或历史 revision。

新的公开包需要排除原始 CAD、派生渲染/碰撞网格，以及嵌入这些几何的 USD、Blend、MJCF、编译物理包和缓存。完成依赖清理及验收后，另行记录新文件名、版本、哈希和装配方法。不会静默替换椅子或修改原训练场景。

公开任务 O07（运行编号 O06）直接使用该椅；其他任务共享办公场景，也可能依赖它。未完成装配时，受影响任务必须明确停止并报告依赖缺失，不生成正常评测成绩，不因省略任务而报告全 40 项结果。

用户取得的原始文件与本地派生文件按厂商许可处理；不得把“本地装配”理解为自动取得再次分发的许可。厂商确认范围后，本页将更新具体授权条件与适用版本。

[厂商版权声明](https://www.wilkhahn.com/en/about/imprint/)
