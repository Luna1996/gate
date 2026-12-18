# 远场细节与无缝交接：设计与执行文档

## 0. 目标与约束

- 解决的问题：远处细节丢失（远场内容被量化成 4 m / 8 m / 16 m 整格）、级别之间与近场→远场之间有可见断层。
- 硬约束：**不做渲染重叠带混合**；级别交接是单一壳面，边界两侧内容由同一规则生成、天然一致。
- 其它：不要求视距更远（覆盖半径不缩小即可）；不能引入移动卡顿；遵守仓库构建/无注释/clippy 规范；不改变相机静止时的静态复用策略。

## 1. 现状诊断

- 远场内容格 = `FAR_GRAIN = 16` 个级体素（[infinite_cubes.rs](C:\code\repo.rust\gate\gate-app\src\infinite_cubes.rs)），世界尺寸 = `FAR_GRAIN * scale / 16` blocks = 4 / 8 / 16 m（[source.rs:19](C:\code\repo.rust\gate\gate-app\src\mc\source.rs#L19) `cell_blocks_of`）。
- 每个内容格整块填一个材质（[source.rs:70](C:\code\repo.rust\gate\gate-app\src\mc\source.rs#L70) `produce_far` → `far_tree`），细结构（窗、树、屋顶、栏杆）在远场被合并。
- 远场数据源：`mc/lod.rs` 细格 `FINE_CELL = 4` blocks（[lod.rs:19](C:\code\repo.rust\gate\gate-app\src\mc\lod.rs#L19)）、`Summary` 的 solid 阈值 `SOLID_MIN_PERMILLE = 16`（[summary.rs:14](C:\code\repo.rust\gate\gate-app\src\mc\summary.rs#L14)），即 4 m 以上粒度加抽稀。
- 近场最粗 1 m（[source.rs:309](C:\code\repo.rust\gate\gate-app\src\mc\source.rs#L309) `grain == 16`）；远场 L1 直接跳到 4 m，且生成规则不同 → 近场边界处几何/颜色突变。
- 级间交接：`trace_far`（[world.wesl:295](C:\code\repo.rust\gate\assets\shaders\voxel_raytrace\world.wesl#L295)）每级只追 `[上一级 shell, 自身 coverage)`，两级量化网格直接切换；`SEAM_MARGIN` 只是窗口预载余量。

## 2. 设计原则

### 2.1 数据规则（Lithium 式）

- 每个内容格占据 `G = 4` 个级体素（与 `ChunkTree` 的 4³ 叶对齐）。
- 粗一级 = 细一级的 2×2×2 降采样，**any-rule**：8 个子格中任一非空即实心；材质取体积多数（tie 用确定的子序），水按 Lithium 规则单独处理。粗级是细级的保守超集：不会出现“细级有、粗级空”的洞。
- 同一份 MC 方块数据（`BlockState` 的 `rep`）作为唯一真源：L1 的格由 2×2×2 blocks 求 any/majority；L2 由 L1 的 2×2×2 格继续 any/majority；更高层同理。近场 chunk 只要可读出同一批 block `rep`，近场与远场在边界上颜色/材质就一致。
- 水的规则：远场按列水位 `water_level` 生成；有限/无限只影响模拟，不影响静态 LOD 规则；粗格仅当子格中 4+ 为水且无任何非水实心时才判为水（与 Lithium 的 liquid 规则一致）。

### 2.2 阶梯（2× 链）

- 远场体素尺寸逐级 ×2，内容格世界尺寸逐级 ×2；每级的窗口 chunk 数保持同一量级，覆盖半径随之翻倍。
- 参考目标（MC 1 m = 16 基础体素，`vpm = 16`）：

| 级 | 级体素 | 内容格（4 级体素） | chunk 世界边长（256 级体素） | 覆盖目标 |
|---|---|---|---|---|
| 近场 | 0.0625 m | 最粗 1 m | 16 m | ±480 m（现状） |
| L1 | 0.5 m | 2 m | 128 m | ~1.0 km |
| L2 | 1 m | 4 m | 256 m | ~2.0 km |
| L3 | 2 m | 8 m | 512 m | ~4.0 km |
| L4 | 4 m | 16 m | 1024 m | ~8.0 km |

- 当前实现里 L1 是 `scale 4 / 内容 4 m`；新表每级在同样覆盖下细节翻倍，且 any-rule 不再吞掉细结构。
- 内容格数：每 chunk `(256 / 4)³ = 262144` 格（固定）；配合均匀 brick 压缩（全同材质的 16³ brick 仍只存一个条目），混合 brick 才展开。

### 2.3 无缝交接（无重叠带）

- 每级覆盖一个严格球壳 `[R_{k-1}, R_k)`（水平半径，`coverage_r`），射线在壳内只由该级回答；`trace_far` 已有该结构，本次不改成交叠。
- 一致性保证：因 2.1 的 any-rule，粗级 = 细级超集；边界处细级存在的几何在粗级不会消失，细级空气处的粗级多出的最多是保守包络（半个粗格），从边界外看没有洞、没有材质突跳（材质同源）。
- 边界位置对齐 chunk 网格（`R_k = (r_out + 1 - SEAM_MARGIN) * chunk_world`）；渲染用 `level_cap` 做径向截断，不需要抖动/混合带。
- 预载余量（窗口大于覆盖半径，`SEAM_MARGIN`）只用于数据装载，不参与渲染交接，不属于重叠带。
- 需求/驻留滞后不能造成洞：某级未驻留时，`trace_far` 用下一粗级从更近处继续（现有 `t_lo` 逻辑需要改为“未覆盖/未驻留则从 `t_min` 接管”），因为粗级是保守超集，不会出现空洞。

## 3. 数据与生成

- L1（2 m 格）直接由 MC 世界数据生成：每个 chunk 覆盖 `128 m = 128 blocks`，`64³` 个 2 m 格，每格取 2×2×2 blocks 的 `rep` 做 any/majority。需要按 section（16³）缓存 block `rep` 的读取器，避免每格反复解包；复用 `world` 列缓存；water 用 `water_level` 列。
- L2+ 不再读世界：由上一级树按 2×2×2 降采样生成（只需查上一级 chunk 树，保守规则），生成成本低。
- 每个远场 chunk 仍用 `ChunkTree`（256³ 级体素、4³ 叶）：以 `grain = 4` 级体素逐格写入（`fill_brick(origin, 4, id)`），与现有 `far_tree` 的 brick 填充方式兼容；水填充沿用 `fill_water` 但按新粒度换算。
- 移除 `summary.rs` 的 4 m 细格与 1.6% 阈值路径在远场的参与；`mc/lod.rs` 可保留给别的用途，但远场不再依赖它。

## 4. 预算与性能（实测）

- LOD v3（`gate-app/src/mc/lod.rs`）：`FINE_CELL=2`（2 m 细格，每 section 16³ 个）、`mid`（4 m）与 `coarse`（8 m）采样层，数据格式版本 3。远场 L1~L4 的生成只读 LOD 文件：L1 用 `decode(level,0)`（细格）、L2 用 `mid`、L3/L4 用 `coarse`；水面高度按 `water_level` 取中位脉再量化到 cell 边界，`produce_far` 不再逐个读存档区块。
- 内存大头是树本身：L1 每 chunk 约 0.53M 字（~56% 格有线），仅靠 `fill_brick` 的 16-extent 合并压不下来（地下 82% 同材质但每 8 m 块都有零星杂材质）。实测页 1 存活需求：v1 ~174M、v2 ~73M、v3 ~17M、v4 ~8.5M 字，合计 ~272M 字，设备绑定上限 2 GiB 对应页 1 536.9M 字，理论装得下。
- 页 1 必须显式限制在 `max_storage_buffer_binding_size/4` 内（`VolumesBuilder::set_page1_cap_words`，`upload.rs` 注入），否则高水位冲满 2 GiB 后新卷拿不到槽，旧实现会把树截断到旧槽容量（产生残缺几何/切片和越界增量上传跳过）。现策略：先给需要扩容的卷单独扩容（`2×need` 提示），全部放不下才清空页 1 按 `1.5×need` 重排；不再截断。一次加载约 11–12 次迁移、2 次重排，告警 0。
- 加载：完全加载约 18–40 s（取决于窗口环），期间近场与远场并行生成；帧率不受影响（远场驻留增量按帧限额）。

## 5. 执行结果

- 阶梯：`FAR_SCALES=[8,16,32,64]`、`VOLUMES=5`（近场 + 4 远场），`GRID_VOLUMES=5`，profiler/卷掩码用 3 bit 掩码；窗口 26×64×26 chunk；覆盖半径 L1~L4 约 1.4 / 3.3 / 6.6 / 10 km（按环从近场外缘起算）。
- 数据：`data/lod/green_field.lod` v3（~162 MB，串行构建 ~10 s）；文件格式与采样规则见 `gate-app/src/mc/lod.rs` 顶部说明。
- 构建：`cargo fmt --all`；`cargo clippy --profile build-fast --workspace --all-targets --all-features -- -D warnings` 全清；`.\target\build-msvc.bat` 成功。
- 验证：近场+远场城市 18 s 左右基本完整，40 s 截图（`data/fix4_40s.png`）无空洞、无切片、无截断告警；原「巨大空洞/永不填满/GI 闪烁」根因是树截断与越界增量上传跳过。

## 6. 风险

- 页 1 容量吃紧：新材料/更大地图会让远场需求超过 536.9M 字，触发重排仍装不下时只 `warn_once` 不挂该卷；下一步只能降低远场窗口/环半径或提高 LOD 单元粗度。
- L1 窗口 26²×2 层 = 1352 chunk 全量驻留；若继续扩大覆盖需先解决树编码密度问题（按 material 合并或更粗 LOD 采样）。
- 加载期 18 s 内近场仍在流式，靠近边缘的远景有空环属正常流式过程。
