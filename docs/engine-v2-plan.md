# Engine v2：Lithium 级性能/水 + Caelix 级逐体素光照

分支：`engine-v2`（从 `restir-gi` 工作树切出，未提交）

## 0. 约束（用户 2026-12-10 确认）

1. 保留逐体素平色：一个体素六个面同一个颜色，不引入逐像素/逐面差异。
2. 不以 Lithium 仓库为 base；全部在我们仓库内实现，允许大规模移植与重构。
3. 不提交未审核代码；先 spike，后评审。

## 1. 目标（可验收）

| 项 | 目标 | 对标 |
|---|---|---|
| 帧时间 | 1038×614 ≤ 8 ms；1920×1080 ≤ 12 ms | Lithium high：5.9 / 13.2 ms |
| 视野 | 1.9 km 连续世界，无弹出 | Lithium 6 级 clipmap |
| 显存 | ≤ 5 GB | Lithium 4.7–5.2 GB |
| 水 | body + column + fall；场景 1–7 全过；无金字塔、水柱连续、A/B 排空 | Lithium sim/water |
| 光照 | 近场 RT NEE + 路径样本 + 降噪；远场 LOD 光；与 Caelix 截图 A/B | Caelix Light BVH + NEE |
| 内容 | Greenfield/MC 导入、编辑器、DLSS、中文 UI 不回退 | 现状 |

目标解释：1 m 体素 + 平色约束下，“Caelix 级画面”指**光照质量**（软影、面光、间接光、反射、雾）达到同级；几何微细节（6.25 cm 轮廓）不在本目标内，除非另开内容分辨率项目。

## 2. 关键选型（已核实）

- 我们已在 **wgpu 30.0.1**（Bevy 0.20-rc.1 依赖），`wgpu-types` 暴露 `EXPERIMENTAL_RAY_QUERY`、`EXPERIMENTAL_RAY_TRACING_PIPELINES`、`EXPERIMENTAL_RAY_HIT_VERTEX_RETURN`。硬件 RT 不必换渲染栈。
- 平色约束下，光照按**体素粒度**计算：每体素一次辐照度/可见性，输出时六面共用；不是逐像素 path tracing。这反而省算力，可缓存、可降噪、可时域复用。
- 水采用 Lithium 的模型，但落在 1 m 网格：每体素一列 water column（亚体素高度 0..1 m）+ body 体积/水位 + 解析 fall stream。渲染按体素输出水面高度、泡沫、吸收，不做逐像素法线。
- 流式不走 clipmap：我们的世界是无限 MC/VOX 源，不是程序化 clipmap。只移植预算上传、pending 未加载、freeze/thaw、brick 掩码、first-sight 调度。

## 3. 现状差距（实测 2026-12-10）

- 我们：1038×614，Greenfield，GPU 跨度 19.0–19.3 ms（≈52 FPS）。
- 逐 pass：dda_glass 3.98、gi_gather 3.70、dda_visible 3.03、dda_refl 2.03、gi_restir_temporal 1.16、gi_resolve 1.00、sun_gather 0.99、dda_shade 0.92、dda_shadow 0.91、upload_grow 8.62/4 帧摊销。
- Lithium：5.89 ms（high，同分辨率），13.19 ms（1080p），4.7–5.2 GB，1.53 M bricks。
- 差距来源：软件 DDA 逐像素、无硬件 RT、无 GPU-driven 裁剪、无 LOD 光照；不是单点优化能补。

## 4. 架构

### 4.1 主可见性

- 保留 DDA（平色、逐体素、无 RT 依赖的降级路径），但改为 GPU-driven：按屏幕 tile 生成 brick 列表，occupancy 位集裁剪，间接 dispatch。
- M0 评估第二条：RT primary（每像素一条 ray，命中体素后平色）。若 RT 更快且稳定，主可见性也走 RT；DDA 保留为无 RT 设备回退。

### 4.2 光传输

- TLAS/BLAS 从 brickmap 构建：每 brick 一个 BLAS（可见面三角形或 AABB，M0 验证 wgpu 能力），流式加载/卸载时增量更新。
- Light BVH：8³ 叶，按功率分层；NEE 在命中点采样；镜面/玻璃按现有 tier 走。
- 逐体素辐照度：每体素每帧 1–4 条样本，按相机距离/移动自适应；ReSTIR 时域复用 + 体素级 SVGF；IRC 继续作为世界空间缓存，条目值由 RT 样本更新。
- 降噪在体素域（不是像素域），输出仍六面同色。

### 4.3 水

- 移植 `lithium-sim` 的 water：Bodies（体积、水位、海）、Columns（CFL、face flux、Manning/Froude 可选）、Falls（解析弧 + 延迟线）、预算（take/scan/discovery）。
- 适配 1 m 网格：column 高度 0..1 m，水面按体素输出；无 pressure/连通器约束（用户已放开）。
- 渲染：水面高度场（每体素一个高度）、泡沫（速度/落差）、吸收/折射复用 glass pass、瀑布用连续 slab 而非方块堆。

### 4.4 流式与上传

- 预算：字节/时间双预算、距离优先、pending 引用、first-sight 调度；治当前 0.2–1 s 的 upload_grow 尖峰。
- 保留 `VolumeGrid` 的 chunk/brick 结构与 MC/VOX 源；增加 GPU occupancy bitset、water column buffer、light BVH 资源。

### 4.5 数据结构

- 保留 64³ chunk / 4³ brick 的 brickmap；新增 GPU 侧 brick 占用位集、体素面三角形池、water column 缓冲、Light BVH 节点。
- 不为 RT 改世界坐标/体素语义；变换在 BLAS 实例层完成。

## 5. 里程碑（每阶段有 gate，不过就回退）

M0（1 周）RT 可行性
- 在 `gate-render` 加实验性 RT 模块：构建测试 BLAS/TLAS，ray query 阴影；对 brickmap 求交。
- gate：1038×614 阴影 pass ≤ 1 ms，或比软件 `sun_gather` 快 2×；wgpu RT 在 4060/Vulkan 稳定。

M1（3 周）逐体素 RT GI
- Light BVH + NEE + ReSTIR/SVGF；与现有 IRC 合并；夜间/室内噪声不高于现状。
- gate：帧时间 ≤ 现状 + 10%，画面 A/B 明显优于现状。

M2（4 周）水
- 移植 body/column/fall；场景 1–7；水面/泡沫/瀑布渲染。
- gate：无金字塔、水柱连续、A/B 排空、60 FPS 下 ms ≤ 1。

M3（4 周）性能
- GPU-driven 主可见性、预算上传、LOD 光照。
- gate：1038×614 ≤ 8 ms、1080p ≤ 12 ms、显存 ≤ 5 GB。

M4（2 周）内容/回归
- Greenfield/MC/编辑器/DLSS/菜单回归；无 RT 设备回退路径。
- gate：现有功能全过，无破坏逐体素平色。

总计约 14 周（单人 + AI 辅助，乐观估计）；M0 结果决定主可见性路线与总工期。

## 6. 风险

- wgpu 实验性 RT 在 NVIDIA 驱动的稳定性、Bevy RenderGraph 集成（需 raw device/pipeline）。
- TLAS 增量更新成本；流式加载时不能全量重建。
- 1 m 水体 column 的 CFL 稳定性；极端落差需要子步。
- 逐体素 RT 样本噪声；需要时域复用与 clamp。
- 许可证：Lithium 为 Apache-2.0；移植代码保留 NOTICE/版权，重写而非整文件复制。

## 7. 流程

1. M0 spike 在 `engine-v2` 分支，不 commit。
2. 每个 gate 提供：帧时间、显存、截图 A/B、失败原因。
3. 审核通过后再进入下一阶段；不合并回 `restir-gi` 直到 M4。
