# 五指手零售物体与纹理：来源核对补充

本轮核对完成，完整来源链仍有明确缺口。本目录用于后续新候选整合；未修改原数据、场景、初态或冻结 rc2，未上传或发布。

## 本轮补齐

- 18 类 NVIDIA SimReady 物体在固定 revision `99bb6c7c1247ff3a1f63e484996336e9e35b9cf8` 下均取得逐资产许可，其字节与包内 18 份声明一致。许可为 CC-BY-4.0，原文、来源链接和哈希一并保留。
- 83 条交付文件与该固定版本的 LFS 内容哈希对应：五指手渲染包 70 条，主场景渲染包 13 条。已从真实交付归档重算 SHA256 和大小；没有用相似文件名当作内容一致的证据。这些是文件条目，不是 83 个独立物体，也不代表整合后网格全部还原到上游。
- 提取 39 份包内小型记录及文本层并校验。历史烘焙记录涉及 12 张贴图；后续 `pbr_uv_fix.usda` 明确覆盖其中 9 张，全部核验交付哈希。历史与修正后的路径分别保存，避免将旧记录当成现行路径。
- 修正记录对应的 12 张贴图中：石灰石地面 3 张、胡桃木台面 3 张、胡桃木背板 3 张、charcoal 3 张。对象名、材质名、源页面和输出哈希已对应。

## 验证边界

本轮检查了归档文件字节、固定 HF 元数据中的 SHA256、包内验证报告以及 USDA 文本覆盖路径。没有启动 Isaac Sim，也没有重新执行完整 USD 合成与网格比较。地面沿用原烘焙记录的三张贴图；其现行使用依据来自包内验证报告。台面、背板和 charcoal 的覆盖路径另外获得文本层佐证。

替换报告记录 18 类物体、381 次使用，但合并 USD/Blend 内每个实例到原始网格的完整对应尚未重新验证。源贴图经过取样、调色、程序节点和烘焙后，输出 SHA256 不会等于源贴图；现有对象和烘焙说明不能替代缺失的原始下载清单和加工输入哈希。

## 还缺什么

| 项目 | 已有证据 | 剩余材料 |
|---|---|---|
| SimReady 合并物体 | 18 类来源、许可和 83 个文件哈希匹配 | 合并网格/实例到原资产的导入、转换对应；不能仅据使用次数认定所有几何已核验 |
| 胡桃木表面 | 官方 CC0 页面、作者、对象和烘焙输出 | 原始 4K 颜色/高度/粗糙度下载哈希、加工脚本或记录，与源 Blend 的绑定 |
| 石灰石表面 | 来源页面、地面对象、三张输出贴图 | 原下载时适用条款或网站澄清，以及输入文件与烘焙的哈希链 |
| charcoal 与其他散列纹理 | 输出记录或部署字节 | 自制归属说明或逐项第三方来源；未匹配不等于无许可 |

优先补回既有 `realism_work/asset_download_manifest.json`、`realism_work/approved_cmf/`、`realism_work/surface_pbr/download_manifest.json` 和 `realism_work/surface_options/manifest.json`。这些是包内文档提到的历史相对路径，本轮未在交付清单中找到；不代表当前机器上一定存在。原作者若保存这些材料，可补到独立审查目录，不改原数据集。

## 许可页面核对

[Poly Haven 的 Natural Walnut Veneer 页面](https://polyhaven.com/a/natural_walnut_veneer) 标注作者 Jenelle van Heerden 和 CC0；[许可页](https://polyhaven.com/license) 对其资产也作同类说明。尚不能仅凭页面证明交付中的每张派生纹理就是该原文件。

[ShareTextures Limestone 1 页面](https://www.sharetextures.com/textures/floor/limestone_1) 标注 CC0，但[许可页](https://www.sharetextures.com/p/license) 又使用带限制的 Custom CC0 表述；[服务条款](https://www.sharetextures.com/p/terms) 对资产分发和平台使用的说明与前者并不完全一致。本轮保留该差异，未断言早先有效的 CC0 授权被撤销，也未自动认定此 benchmark 分发已获许可。没有加入该站的自动下载器。

## 使用这些补充材料

保留 `third_party/simready-notices/` 原文、`resources/simready-asset-attributions.json` 的来源身份，以及项目已有变更说明；不得把某一资产的许可套用整个混合场景。资源文件路径只是归档内位置，补充包不包含模型权重或重新打包的大场景。

整合时创建新候选，更新资源/声明清单并重新封存。当前候选维持冻结状态。发布仍由用户手动完成。
