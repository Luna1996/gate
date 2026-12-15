# 硬件光追后端（engine-v2）实施计划

## 0. 前置结论（M0 已实测，RTX 4060 Laptop / Vulkan / wgpu 30）

| 项目 | 数值 |
|---|---|
| 1024 BLAS / 210 万三角形冷构建 | 26.4 ms |
| TLAS 全量重建 1024 / 8192 / 32768 / 65536 实例 | 0.44 / 1.47 / 4.86 / 10.36 ms |
| 1080p，1 主射线 + 8 阴影射线 | 1.65–1.82 ms |
| 1080p，1 主射线 + 1 阴影射线 | 0.63 ms |
| 16³ / 32³ / 64³ 体素块单块 BLAS 构建 | 0.036 / 0.082 / 0.610 ms（示例网格） |

判读：

- 射线成本不是问题：即使 9 条/像素也只有 1.7 ms，2 弹射 + NEE 预计 2–4 ms/1080p。
- BLAS 可以按块增量重建，单块更新便宜；冷构建只发生在加载。
- TLAS 是唯一需要设计的部分：65k 实例全量重建 10 ms，不能每帧做。实例单元取 **64³ 体素**（4×4×4 个 16³ brick），把 2 km 视距的表面实例压到 1–3 万，TLAS 重建 2–5 ms，且只在实例集合变化（流式加载/编辑）时重建。

## 1. 目标与非目标

目标：

- 同一份世界、同一画风（逐体素平色、一个体素六个面同色）下，把直接光软阴影、天空可见度、1–2 弹射漫反射 GI 做成路径追踪。
- 保留现有软件 DDA 作为可切换后端；RT 不可用时自动回退，行为与今天一致。
- 主射线也走 RT（Caelix 路线），DDA 只保留给回退路径与拾取/编辑。

非目标（本阶段不做）：

- 不追求 Caelix 的 6.25 cm 微体素；仍是 1 m 体素。
- 不做实时路径追踪的完全收敛；用 1 spp/帧 + 时域累积 + 空域降噪。
- 不重写流式/世界生成/物理；只新增渲染后端与它需要的场景镜像。

## 2. 模块划分

`gate-render/src/rt/`：

- `mod.rs`：`RtContext`（设备/队列、特性与 limits 探测、关闭时整模块 no-op）、`RtBackend` 资源根。
- `scene.rs`：`RtScene`。持有 region → BLAS 句柄、实例表、TLAS、脏 region 队列；`sync(&VolumeGrid, &Camera)` 每帧产出一份待构建列表。
- `mesh.rs`：64³ region 的表面网格生成（六面 quads，无共享顶点，`OPAQUE`），输出 vertex/index 缓冲；只对脏 region 生成。
- `tlas.rs`：实例分配/回收；流式挂载/卸载与编辑触发的实例增删；每帧最多一次 TLAS 构建，超过预算顺延。
- `gi.wesl` / `rt_gi.wesl`：主射线 + G-buffer、1–2 弹射路径、太阳/天空 NEE、逐体素材质查表、时域重投影。
- `denoise.rs`：SVGF 风格 à-trous（法线/深度/体素键引导），1/2 分辨率 GI 上采样。
- `history.rs`：相机矩阵历史、voxel key 重投影、历史钳制。

与现有代码的边界：

- `gate-render/src/brickmap/` 的 DDA 管线不动，作为 `RenderBackend::Dda`。
- 新增 `RenderBackend::Rt`，由 `gate-render/src/lib.rs` 按设备特性与设置选择。
- 颜色/材质仍从 `Palette` 读；逐体素平色规则在 RT 着色里同样成立（同一体素所有面同色，GI 也量化到体素）。
- 水面在 RT 下有独立几何（见 M3），不直接复用有限水体的立方体网格。

## 3. 里程碑

### M0 可行性 spike（已完成）

- `gate-render/examples/rt_spike.rs`：设备/特性、BLAS/TLAS、ray query 阴影。
- `gate-render/examples/rt_scale.rs`：实例扩展性、体素块 BLAS 构建成本。
- 验收：1080p 9 射线 ≤ 2 ms；65k 实例 TLAS 成本已知；体素块 BLAS 更新 ≤ 0.7 ms。

### M1 RT 核心与主射线（1 周）

- `RtContext` + 特性探测 + 关闭回退。
- `RtScene`：64³ region 网格化、BLAS 池、TLAS 构建；静态场景首次构建。
- 主射线 pass：G-buffer（position、normal、voxel id、palette id），与 DDA 的命中保持在 1 体素内一致。
- 验收：静态场景 RT 主射线画面与 DDA 对照，逐像素差异仅限边缘；整帧 GPU ≤ 6 ms @1080p。

### M2 直接光与 GI（1 周）

- 太阳软阴影（角径采样）+ 天空可见度 + 2 弹射漫反射。
- 1 spp/帧 + 时域累积（相机重投影，voxel key 校验）+ à-trous 降噪。
- 验收：静止 1 s 内收敛；移动时无明显拖影/漏光；与现有软件 GI 对比，噪声与偏差在可接受范围。

### M3 水面与水的 RT 表示（1 周）

- 有限水柱高度场网格（每列一个顶面 + 侧面），无限水体素参与同一高度场。
- RT 下的水材质：吸收、Fresnel、泡沫；fall stream 用解析管道/弧线参与求交。
- 验收：海边水渠、瀑布、坑洞排水三案例在 RT 后端下视觉连续、60 fps。

### M4 流式、LOD 与编辑（1 周）

- region 加载/卸载与 TLAS 实例增删；每帧 TLAS 预算（1 次构建，超时顺延）。
- 编辑触发的局部 BLAS 重建；与现有 `WaterSim` 的写回路径对齐。
- 粗 LOD 的液体规则（≥4/8 子体素且无实心）防止远处水面抬高。
- 验收：飞行/传送不出现长时间黑块或旧几何；编辑响应 ≤ 1 帧。

### M5 整合与回退（1 周）

- 设置项：渲染后端（DDA / RT / 自动）；UI、locale、config。
- 能力探测失败、显存不足、驱动异常时的自动回退与日志。
- 验收：两后端都能跑通三案例；RT 关闭时行为与当前完全一致。

## 4. 关键风险

| 风险 | 应对 |
|---|---|
| TLAS 重建在流式飞行时超预算 | 64³ 实例 + 每帧至多一次重建 + 超时顺延；飞行时允许一帧旧结构 |
| BLAS 内存随视距增长 | region 池化 + 距离裁剪；先只保留可见/近场 |
| 降噪质量不足 | 体素键引导 + 法线/深度权重；必要时提高 GI 分辨率到 1/1 |
| 水面与体素几何两套表示不一致 | 水柱高度场由模拟每 tick 生成，渲染与碰撞共用同一份 |
| 驱动差异（AMD/Intel） | 特性探测 + 回退；ray query 仅 Vulkan，D3D12 后续再接 |
| 编辑时 BLAS 重建抖动 | 脏 region 合并、每帧预算、编辑高峰期降级到 DDA 阴影 |

## 5. 命令

```bash
cargo build --profile build-fast -p gate-render --example rt_spike
cargo build --profile build-fast -p gate-render --example rt_scale
cargo build --profile build-fast -p gate-app
```
