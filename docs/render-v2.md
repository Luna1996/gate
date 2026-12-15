# 渲染管线 v2：AABB + DDA 硬件光追

## 0. 目标与硬约束

- 画风保持**逐体素材质平色**：一个体素六面共用一个颜色/材质；光照允许逐像素。
- 1 m 体素、天然无界、流式加载；2 km 级视野。
- 求交**不用三角形**：每非空 brick 一个 AABB，BLAS 按 chunk，TLAS 按 chunk 实例；shader 内 ray query + 复用现有 brickmap DDA。
- 光传输走 **1spp path tracing + NEE**，bounce 2–4，接 **DLSS Ray Reconstruction**；非 RTX / 无 `nvngx_dlssd.dll` 回退旧管线。
- 旧 DDA/GI/IRC/ReSTIR 路径保留为 `Legacy` 后端，环境变量 `GATE_RT=1` 切新路径。

## 1. 可行性依据

- Caelix：`scene.h` 的 BLAS 建在 AABB 行上；`caelix_scene_trace.hlsl` 用 ray query 遍历，对每个 candidate 跑 `caelix_brick_trace.hlsl` 的 brick DDA，再 `rayQueryGenerateIntersection`。零三角形。
- Lithium：`accel/build.rs` 用 `BlasGeometrySizeDescriptors::AABBs`；`gather.rs` 每非空 brick 一个 AABB 并 clamp 到实心体素；`trace_rq.wgsl` 同样 ray query + DDA。
- 我们已有 GPU 端 brickmap（节点/调色板）和 `trace.wesl` 的 DDA 遍历（`trace_chunk_opaque`），RT pass 直接复用，不需要新建体素存储。

## 2. 分层

```
主线程 (gate-app)                      渲染线程 (gate-render)
VolumeGrid ── AABB/体素快照 ──通道──▶ RtWorld (BLAS/TLAS + 缓冲)
                                              │
相机 ──────────────────────────────▶ RtPass (primary + PT + NEE)
                                              │
                                        G-buffer ──▶ DLSS RR ──▶ blit
```

- 主线程只做只读快照：按 chunk 产出 `BrickAabb` 列表、`chunk_base`（brickmap slot）、体素版本号；通过现有上传通道送渲染线程。
- 渲染线程持有 `RtWorld`：每 chunk 一个 BLAS，每 brick 一个 AABB；TLAS 实例 custom = chunk slot；`ChunkMeta { origin, bricks, base }` 供 shader 取 DDA 入口。
- 旧渲染路径与新路径共用 `brickmap` 的 GPU 缓冲；新路径只额外持有 TLAS + `ChunkMeta`。

## 3. 数据层

- **Brick**：16³ 体素。AABB 24 B（min/max vec3），BLAS 每 chunk 最多 4096 个 AABB；空 brick 不建。
- **AABB 收紧**：`BrickState::Solid` 用整砖；`Mixed` 扫 4³ 子节点（新增 `ChunkTree::brick_solid_bounds`）取实心 min/max，AABB 只包实心体素。
- **ChunkMeta**：`origin: vec3<f32>, bricks: u32, base: u32`（base 为 brickmap 槽位，shader 用它取节点数组）。
- **流式**：只对相机球半径 `R`（默认 512 m）内、已 mount 的 chunk 建 BLAS；半径外回退旧 DDA 远景/粗 LOD。TLAS 每帧增量重建，BLAS 按脏 chunk 重建，预算 2 ms/帧。
- **体素数据**：复用现有 brickmap 节点/调色板上传；不复制第二份体素。

## 4. 着色器

### 4.1 `rt/primary.wesl`

- 相机射线 → `rayQuery` TLAS；`RAY_QUERY_INTERSECTION_AABB` 候选 → 由 `instance_custom_data` 取 `ChunkMeta`，由 `primitive_index` 取 brick 局部原点（`(x,y,z)*16`）。
- 计算 AABB 的 `t_enter/t_exit`；把射线起点推进到 `t_enter+eps`，调用 `trace_chunk_opaque(chunk_base, chunk_min, ...)`，`t_max = t_exit`；命中后 `rayQueryGenerateIntersection(t_hit)`。
- 输出 G-buffer：世界位置、法线、材质 id、线性深度、motion vector、specular hit distance（glass）。

### 4.2 `rt/pt.wesl`

- 1spp；bounce 2–4；每 bounce 做 NEE（太阳 + 自发光 light BVH，第二阶段接入）。
- 材质：GGX（roughness/metalness 来自 palette），emissive 直接发光，transmission 走 delta chain（Fresnel/折射/Beer-Lambert/全反射/棋盘格分支）。
- 次级射线同样走 ray query + DDA；光源采样走 light BVH（先暴力列表，后 BVH）。

### 4.3 `rt/resolve.wesl`

- 打包 RR 输入：color、diffuse albedo、specular albedo、normal+roughness、depth、mvec、specular guide。
- 调 `dlss_wgpu` 的 `DlssRayReconstruction`；无 RR 时回退时间累积 + 空间降噪。
- RR 输出即最终颜色；关闭 FXAA/旧 TAA，交给 RR。

## 5. DLSS RR 集成

- 依赖 `dlss_wgpu 6.0.1`（已有 `DlssRayReconstruction`）；需补 `nvngx_dlssd.dll`（当前 `deps/dlss` 只有 `nvngx_dlss.dll`）。
- 内部分辨率沿用现有 `responsive.rs`；RR 激活时禁用 DLSS SR，二者互斥。
- 非 RTX / 缺 dll：`RtPass` 仍可跑，但只输出 1spp + fallback 降噪，菜单标"RT 关闭"。

## 6. 性能预算（1038×614，RTX 4060 Laptop）

| 项 | 预算 |
|---|---|
| primary + DDA + G-buffer | 3.0 ms |
| PT 2 bounce + NEE | 4.0 ms |
| RR | 2.0 ms |
| BLAS 增量 + TLAS | 0.5 ms |
| 体素/AABB 上传 | 1.5 ms |
| 合计 | ≤ 11 ms |

- 阴影/反射/GI 不再单独 pass：全部由 PT 射线承担，省掉现有 ~7 ms 的 shadow/refl/GI pass。
- 1spp 噪声由 RR 承担；RR 不可用时靠 2–4 帧累积。

## 7. 里程碑

- **M0**（已落）：`gate-render/src/rt/mod.rs` 的 AABB gather + BLAS/TLAS + `ChunkMeta` 缓冲 + bind group layout。
- **M1**：AABB 收紧（`brick_solid_bounds`）、主线程快照通道、渲染线程 `RtWorld` 生命周期（挂载/卸载/脏 chunk 增量）。
- **M2**：`rt/primary.wesl` 主射线 + `trace_chunk_opaque` 复用 + 调试图（brick/voxel 命中色）。
- **M3**：G-buffer + 直接光/NEE（太阳、自发光）。
- **M4**：2 bounce + glass delta chain；关闭旧 GI/反射 pass。
- **M5**：DLSS RR 接入 + fallback；`GATE_RT` 开关与两后端共存；性能验收。

## 8. 风险

- wgpu 30 的 `EXPERIMENTAL_RAY_QUERY` 仍是实验特性，锁 `=30.0.1`，升级需重测。
- 每 chunk 4096 个 AABB 的 BLAS 构建成本；必须增量 + 预算，否则会卡帧。
- 体素数据不能二次上传；RT 与旧 DDA 共用 brickmap 缓冲，buffer 生命周期由旧路径持有。
- RR 仅 NVIDIA；AMD/Intel 回退旧路径，菜单需明示。
- 逐像素光照与"逐体素平色"的观感冲突：材质色严格逐体素，只有光照/阴影允许逐像素。

## 9. 回退与验收

- `GATE_RT=0`（默认）：旧 DDA 管线，行为不变。
- `GATE_RT=1`：新 RT 管线；两条路径都可启动、都可截图对比。
- 验收场景：greenfield 城市（远景 + 室内）、water_test（透明/反射）、洞穴（单光源）、2 km 高度场（AABB 数量与 BLAS 构建）。
- 验收指标：1038×614 下 ≥ 60 FPS；AABB 构建 ≤ 2 ms/帧；无逐体素颜色跳变。

## 10. 进度

### M1（已完成，2026-12-14）

- gate-render/src/rt/mod.rs：主世界增量产出 AABB（每 brick 一条，Solid 整砖 / Mixed 收紧到 `brick_solid_bounds`），ExtractResource 共享队列；渲染世界每帧串行建 BLAS，TLAS 用实例 custom = chunk 序号。
- 预算：feed 32 chunk/帧 + 1.5 ms；BLAS 32 条/帧；TLAS 容量 2 的幂；BLAS 与 TLAS 分两次提交（wgpu 要求先建 BLAS 再建 TLAS）。
- 距离裁剪：RtFocus（gate-app 相机系统写入）+ 1024 半径，只建相机周围 chunk；远景留给旧 DDA。
- 实测（GATE_RT=1，greenfield，1038×614）：170 chunk / 287k AABB，单次 flush 0.6–0.9 ms，60 FPS；启动初帧全量建完约数秒，期间不卡帧。
- GATE_RT 未设置时 RT 系统直接返回，零开销。
- 相机跟随：焦点每移动 128 体素，把新半径内的 resident chunk 重新入队（`Ensure` 只补缺失 chunk，已有 BLAS 不重建）；每次 flush 先剔除半径外的 chunk 并重建 TLAS。编辑/加载走 `Upsert`，命中已有 chunk 时就地替换 BLAS，不会重复追加。

### M2（已完成，2026-12-14）

- `EXPERIMENTAL_RAY_QUERY` 已开启；新增 `rt_visible` 入口（`main.wesl` 内 `enable wgpu_ray_query` 后从 `rt_tlas` 取最近 AABB，再从入口点用 `world_raycast` 走 brick 内 DDA）。输出写 `dda_vis`/`dda_nrm`，格式与 `dda_visible` 一致，`dda_shade`/glass/reflection 不改。
- TLAS/metas 用独立 layout（binding 0/1），`dda_visible` 的 bg0 由 `dda.rs` 在 prepare 时按 `perf_entries + binding 40` 重建；只对 visible pass 生效，其余 pass 仍用旧 bg0。
- RT 队列改增量：resident/edit 日志 → 每帧 32 chunk、1.5ms 预算；BLAS 每帧 32 条；TLAS 容量 2 的幂；BLAS/TLAS 分两次提交。焦点单位是米，chunk 是体素，`feed`/`flush` 用 `voxel_per_meter` 换算。
- `rt_visible` 在 TLAS 未命中时回退 `world_raycast` 全量 DDA，因此 TLAS 覆盖不足只损失加速比，不损失画面。
- 关键发现（2026-12-14，greenfield 全量）：全城 5340 chunk / 15.9M brick AABB / 5.6 GB 常驻，TLAS 每帧重建 1.6–8.3 ms ⇒ 全量 TLAS 不可用。现有 1024 体素裁剪半径在 16 vx/m 下只有 64 m，远景全部回退 DDA，RT 实际只加速近景。
- 结论：RT 主可见性必须有 **clipmap LOD**（每层降采样 + 每层 BLAS + 按像素/实例选层），否则内存与 TLAS 重建都不可接受。该子系统作为 M2.5，先于 RR。

### M2.5（已完成，2026-12-14）

- 4 层（brick 合并 1/2/4/8 → 体素 16/32/64/128），按 chunk 原点距离 2048/4096/8192 体素选层；`chunk_aabbs(grid, coord, level)` 先取 fine brick 紧包围，再按 `step = BRICK << level` 量化 `min` 并 union 合并，level 3 的 AABB 数约为 fine 的 1/8。
- TLAS 实例 custom 仍是 chunk 序号；`ChunkMeta.pad[0]` 存层号。半径 65536 体素（4 km）覆盖 2 km 高存档机位；`RtFocus` 移动 128 米时重算层与半径内 chunk。
- 提交策略：本帧只要建了 BLAS，就只提交 BLAS 并把 `tlas_dirty` 置回；TLAS 只在没有 BLAS 构建的帧重建（250 ms 节流），且同一帧新建的 TLAS 必须当帧建完。否则 wgpu 报 "Blas/Tlas used before it is built"。
- 实测（GATE_RT=1，greenfield，1038×614，存档机位）：4416 chunk / 31.9k 粗 AABB，TLAS 重建 0.7–2.5 ms（约 1 次/s）；RT 常驻内存与基线基本一致（RT 6.0 GB vs 基线 6.1 GB，世界流式自身占大头）；画面与旧 DDA 肉眼一致。
- 局限：level 3 的 8 m 保守 AABB 在远距离会轻微过遮挡；level 0/1 尚未用地面机位验收；`rt_visible` 只在 TLAS 命中时加速，miss 仍回退全量 DDA。

### M3（进行中，2026-12-14）

- M3a：RT 太阳阴影 `rt_shadow`（`GATE_RT_SHADOW=1` opt-in）。复用 `bg0_rt`/`perf_rt_bg0`；不透明面每条太阳射线先 ray query 找下一 AABB 候选，再从候选内推进 256 体素段做 DDA 确认，最多 8 轮；透射面仍走旧 `sun_transmittance`。
- 实测（profile，1038×614，greenfield 存档机位）：`gate_dda_shadow` 0.91 ms（DDA）→ 0.93 ms（RT），无收益；其他 pass 不变。原因：阴影射线短，brick map 的 DDA 已能跳过空 brick，ray query 的固定开销抵消了收益。
- 结论：RT 只对长射线（主可见性、玻璃、反射）有结构收益；RT 阴影保留 opt-in，不默认启用。
- 下一步：G-buffer + RR 输入（diffuse/spec albedo、normal+roughness、depth、mvec、specular hit distance）。

### M3b：DLSS RR 接入（已跑通 opt-in，2026-12-14）

- G-buffer 由 `dda_shade` 直写：`gbuf_albedo`（Rgba8Unorm，binding 41）、`gbuf_spec`（Rgba8Unorm，42）、`gbuf_nrm`（Rgba16Float，normal*0.5+0.5，alpha=roughness，43）。三者与 DDA 输出同分辨率（`scale.size`），在 `bg0_perf`/`bg0_rt` 中均为 `texture_storage_2d`。
- 天空与透射面写默认值（albedo 0、normal +Y、rough 1），保证 RR 输入无空洞；不透明面在 `dda_shade` 里用 `fetch_material` 取逐体素材质。
- `gate-render/src/dlss.rs`：`SrCtx.dlss` 改为 `Upscaler::{Sr,Rr}`；`GATE_RR=1` 且探测到 `ray_reconstruction_supported` 时创建 `DlssRayReconstruction`（`RoughnessMode::Packed`、`DepthMode::Linear`），否则仍走 SR。
- RR 参数：diffuse=`gbuf_albedo`、specular=`gbuf_spec`、normals=`gbuf_nrm`、specular guide=`SpecularMotionVectors(mvec)`（静态场景占位）、color=`DdaColorView`、depth/mvec 沿用现有低分辨率输入、partial size=`scale.size`、motion scale 同 SR。
- 验证（RTX 4060 Laptop，1280×720 Quality → 内部 853×480，greenfield 存档机位）：日志 `DLSS 上下文 → … RR`；连续运行无 validation error、无 `DLSS eval` 失败；静态截图画面正常（与 SR 无肉眼可见差异）。
- 玻璃 overlay：`dda_shade`/`dda_glass` 额外写 `gbuf_pre`（44，曝光后的背景色）与 `gbuf_overlay`（45，`rgba(col,1)`）；RR 参数 `transparency_overlay=Premultiplied`、`color_before_transparency=gbuf_pre`。玻璃像素按不透明层参与重建（alpha 恒 1）；未单独追踪玻璃后方背景，属可用近似。
- 动态验收：bench fly + RR，连续 15 帧 1280×720 截图与 60fps 录屏逐帧检查，几何边缘无可见拖尾/双边缘/旧帧残留；薄快速物体（电线、细杆）采样不足仍有残余风险。
- 性能（1280×720，greenfield 存档机位，vsync off）：RR Quality（内部 853×480）PACE 52–66fps；SR 1/1 PACE 49–59fps。RR 以更低内部分辨率取得更高帧率，且画面无可见降质。
- RR 现由 `视频/光线重建` 菜单开关控制（`DlssSettings.rr`），`GATE_RR=1` 仍可强制开启；开关在运行时切换会重建 RR/SR 上下文。默认关闭，路径完全不变。

### M3c：RR specular guide 接真实反射命中距离（2026-12-14）

- 新增 `gbuf_spec_hit`（`R32Float`，全分辨率）：`dda_shade` 经 `gbuf_store` 写 0（非反射像素）；`dda_refl` 对 ray 反射把 `rhit.t`（DDA 体素空间距离，与 `dlss_depth_tex` 同单位）写入对应像素。`gbuf_spec_hit` 在 perf/RT 两套 bg0 中都是 binding 46。
- 反射 pass 的 group0 是 `bg0_layout`（`refl_compose_bg0`），不是 perf layout；因此额外在 group7 的 `refl_read` 布局加 binding 25（write-only `R32Float`），`dda_refl` 直接写 `refl_spec_hit`，compose 不读。`refl_write` 布局不加，避免影响只写队列的管线。
- 相机矩阵：`extract_camera_config` 另插入 `DlssCameraRows { world_to_view, view_to_clip }`，由 `DdaCameraConfig` 重建：`view = look_at_mat4(position_world, position_world + forward, Y)`，`proj = view_proj * view.inverse()`，数组按行主序 `m.transpose().to_cols_array()`；体素空间，与 depth 一致。
- `dlss.rs`：`dispatch_dlss_eval` 参数改为 `SystemParam` 分组（避免 8 参 clippy）；RR 分支在有 `DlssCameraRows` + `gbuf_spec_hit_view` 时传 `SpecularHitDistance { texture_view, world_to_view_rows_array, view_to_clip_rows_array }`，否则回退 `SpecularMotionVectors(mvec)`。
- 验证（RTX 4060 Laptop，1280×720 Quality → 853×480，greenfield 存档机位，`GATE_BENCH=orbit GATE_RR=1 --rt`）：日志 `DLSS 上下文 → … RR`；无 validation error / eval 失败；PACE 62–67fps；截图正常，楼体/玻璃边缘无可见异常。
- 命中距离按“每像素主镜面反射请求”写：不透明面走 `queue_refl_chain`（`aux.z=2`），反射链首跳命中后把 `h.t` 写入 `refl_spec_hit`；玻璃/水面的穿透链请求（`aux.z=1`）仍后写覆盖，同一像素同时有镜面与玻璃请求时以最后一次为准（罕见）。非反射像素保持 0，NGX 按“无位移”处理。
- 菜单验收：`data/config.orbit.toml` 置 `video/dlss=质量`、`video/rr=true`，不设 `GATE_RR` 启动，日志 `DLSS RR → on`、`DLSS 上下文 → … RR`；截图正常。RR 上下文按 `mode/rr/out_size` 三元组判等，运行时关开关会回落到 SR。
- 能力置灰：`apply_dlss_availability` 按 `rr_supported = super_resolution_supported && ray_reconstruction_supported` 设置 `video/rr` 开关的 `disabled`，不支持时取消勾选；无 dlss 特性的构建恒置灰。

### M4：反射 2 bounce（2026-12-14，DDA 路径）

- 原 M4 的「关闭旧 GI/反射 pass」按 RT 路径追踪器设计；当前已验证的架构是 DDA + RR，故不关闭旧 pass，2 bounce 落在 DDA 反射 pass 内。
- `main.wesl` 抽出 `reflect_surface_radiance`（原首命中着色：法线、材质、云影/软影、GI merge、BRDF、自发光、空气透视）。`refl_shade_ray` 首命中后，对非透射、`tier>=1`、`roughness<=0.45` 的表面追加一条镜面反射射线：`dir2=reflect(dir,rn)`、`org2=rhit.point+rn*0.01`，权重 `fresnel_schlick(f0_of(mr),cosθ)`；次命中用轻量 `reflect_surface_light`（太阳 NEE + 天空 + 自发光，不含软影/GI），未命中取 `sky_primary`。
- 玻璃链未新增 RT delta chain：`shade_face` 内已有流体折射链 `trace_glass_water`，普通玻璃沿用屏幕空间背景合成；本轮不改变玻璃外观。
- 首编译成本：`dda_refl` 22.9 s → 34.6–35.0 s（仅 shader 变更后首次编译，`data/pipeline-cache.bin` 命中后为 0）；实测 RR 质量档 PACE 63.9–67.1 fps，与加入前持平；greenfield 截图无异常。

### 帧率：距离 LOD 与 GI 1/8（2026-12-14）

- 玻璃链与反射按相机距离门控（`main.wesl`）：`GLASS_TRACE_M = 64.0`、`REFL_LOD_M = 64.0`，单位米，按 `voxel_per_meter` 换算，与体素密度无关。
  - 超过阈值的玻璃按不透明面着色（`glass_w = 1`），不再走 `trace_glass` 链；超过阈值的面不 `queue_refl_chain`，也不从漫反射里扣镜面项。
  - 水（fluid）路径不受影响：仍按 `glass_q` 与水面反射阈值处理，避免水面反射在远处消失。
- 静止机位实测（1280×720、DLSS off、vsync off、greenfield 存档机位）：基线 54.5fps；加 64m 玻璃+反射 LOD 后 81.8fps；再把 `render/gi/res` 调到 1/8 后 102.0fps；orbit 机位 103.1fps。
- 视距：`game/world/load_radius` 从 2 chunks（约 32m）提到 16 chunks（约 256m 全分辨率驻留），帧率不降（静止 81.8→84.1，噪声内）；远场 LOD 覆盖到 ±7.68km 不变。
- 画质：GI 1/8 与 1/4 的截图亮度均值一致（110.7/117.0/136.6 对 110.7/117.1/136.8），未见漏光/发黑；远处玻璃变实、远处镜面反射关闭属于有意取舍。
- 注意：`render/gi/res`、`load_radius` 是用户设置，只在基准配置里验证，不改默认值；默认仍是 1/4 与 2 chunks。

### 帧率：流式挂载上限（2026-12-14）

- 移动时低帧尖峰来自流式窗口位移：一帧内批量 mount/unmount（日志 `DEMAND batch 8192`、`STREAM … unload 271`），GPU 上传与 brick 缓冲分配同步抖动；CPU `STREAM` 本身只有 2–3 ms/帧。
- 每卷每帧 mount 上限改为 16 chunk / 512K words（`gate-app/src/infinite_cubes.rs`，原 48 chunk / 1M words 全局），fly r8（1280×720，LOD 64 m，GI 1/8，vsync off）：avg 65.3 → **97.5 fps**，min 52.9 → **81.2**，<40 fps 帧 0。
- 代价：初次装载与远场补齐约慢 2–3×，可接受；unmount 限流（16/帧）实测更差（avg 42.4），已回退，批量卸载不是主因。

### 帧率二轮：移除全部距离门控（2026-12-14）

- 玻璃与反射不再有距离开关：`GLASS_TRACE_M` 与 `REFL_GI_MERGE_M` 全部删除，任意距离都走 `trace_glass`、`queue_refl_chain` 与反射命中点的 GI merge；`queue_refl_chain` 的 `no_gi` 位一并移除。GI 仍为 1/4，射线距离未被截断（无「48m 未命中当天空」）。
- 流式每卷每帧 mount 上限 32 chunk / 1M words，与 Lithium `max_inserts_per_frame = 32` 对齐。
- 无损实测（1280×720，vsync off，greenfield 存档机位）：原生渲染静止 r16 avg **56.1**（基线 54.5，min 53.3）；fly r8 avg **69.9**、min 47.8；开启 DLSS RR Quality（内部 853×480）后静止 avg **62.0**、min 60.7，fly avg **69.2**、min 56.3。
- 结论：原生静止仍差约 1.1 ms 才到 60；下一步只能做结构性无损优化——玻璃/反射按体素去重缓存、`gi_resolve` 脏槽跳过、pass 合并，不再用距离降级。

### 帧率三轮：无损结构性优化（2026-12-15）

- `gi_resolve` 只解析本帧被写入的槽：`irc_accumulate` 把脏槽推入 `irc_dirty` 表（`irc_dirty_mark` 去重），解析后清空；逐帧全槽扫描改为 `gi_sweep` 轮巡，负责回收与 `het` 衰变。逐 pass 剖析（profile 构建，同视角）：`gi_resolve` 0.93 → **0.34 ms**，新增 `gi_sweep` 0.09 ms；残留槽位不再被解析。
- `gi_resolve` / `gi_merge_drain` 的 dispatch 加上限并用 stride 循环；`dda_refl` 的太阳/天空参数提到循环外；`cloud_sun_shadow` 改为仅在 `dot(n, sun) > 0` 的分支内计算（`dda_shadow`、`refl_shade_ray`、`reflect_surface_radiance`、`refl_env_chain`）。实测云阴影在 shadow pass 中只占约 0.05 ms。
- 尝试并回退：玻璃按体素-面去重（claim 表 + 缓存 + fill pass）使 glass pass 2.79 → 3.95 ms、整帧变慢，已完整还原（`glass_first` / `glass_col` / `dda_glass_fill` 均已移除）。
- 最终实测（1280×720 原生、vsync off、greenfield 存档机位、orbit bench 末 15 个 2 s 窗口）：avg **58.71 fps**、min 55.4、max 59.5；移除距离门控后的基线为 56.1，净增约 +4.6%。仍未达 60 fps（差约 0.37 ms）。
- 剩余耗时集中在全屏 `dda_visible` / `dda_glass` / `dda_refl` 的体素遍历（内存带宽/延迟受限）与长 GI 射线；继续无损需要体素数据布局压缩或 pass 融合级别的改造，未在本轮实施。本轮未恢复任何距离门控。
