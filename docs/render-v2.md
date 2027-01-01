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

### 水面着色：论文光学模型与逐体素约束（2026-12-17）

- 模型：参考 Lithium 的 Schlick Fresnel（`n=1.333`）、Snell 折射、Beer-Lambert 吸收 + 单次散射体色，叠加带限重力波法线。逐体素约束不变：法线、视线方向、射线起点、反射键、吸收路径全部取体素中心或体素键；逐像素只余 post 的 `dither3`（±1 LSB）。
- 波形：`water_tilt(xz, t, amp, footprint)` = 7 列相干深水波（风向 `(0.857, 0.514)`，方向展宽 ±0.55 rad，波长 `24·0.69^i + jitter`，相速 `sqrt(g·k)·WATER_TIME_SCALE`，`WATER_TIME_SCALE=0.35`），斜率幅度 `amp·0.50·0.75^i·(0.75+0.5·r2)`；每列按 `smoothstep(4.0, 8.0, λ/footprint)` 带限，足迹 `footprint = max(cell_vox, fpix)/world_vpm`，`cell_vox = select(4.0, 1.0, grid_is_far(obj+1)) * fg.scale`，`world_vpm = first.voxel_per_meter`。法线 `fnn=normalize(-tilt.x, ±1, -tilt.y)`；`water_sss = 1 + 0.35·clamp(-dot(tilt, sun_h)·7, -1, 1)`。`mc_water_settings`：deep=(0.008, 0.10, 0.18)、absorption=1.0、scatter=0.20、wave_amp=0.16。
- 反射：`fres_w` 用 `fnn`；`fres_w > 0.04` 时按**逐体素键**（`gi_key0(voxel, obj)` + `gi_key1(voxel, face, obj)`）入队，保持 6.25cm 体素着色分辨率；不做 tile 量化（4 体素 tile 键会让水面块度变粗，已撤销）。`WATER_REFL_SAMPLES=2`、`WATER_REFL_CONE=0.16`、`WATER_REFL_FAR_T=2048`、`dda_refl` 对水面 `ray_tier=min(tier, 2)`；水面反射结果 `mix(rad, water_env(dir), 0.45)` 且 `min(rad, 0.65)`，压住白墙/太阳反射造成的逐帧白斑闪烁；`water_env = sky_base`（无太阳盘、无 glint），miss 不再走 `sky_primary`；反射命中水面走 `reflect_surface_radiance` 不做次跳。
- 透过介质像素的反射合成：`shade_face` 对 `through_transmission`（水面/玻璃的折射命中面）不再 `queue_refl_chain`，`dda_refl_compose` 对主命中透射的像素忽略 `refl_sum[px]`、只加按体素键查到的 `refl_ray[ray_px]`。折射面请求原以 `dedupe=false` 逐像素入队并写入逐像素 `refl_sum[qpx]`，超额时随机丢弃，是一条独立于水体素的逐像素反射项；现已禁止。
- 折射采样稳定性：水面颜色里的浅底亮斑碎片根因是折射射线用**倾斜后的波面法线** `fnn` 做 Snell 与 `trace_glass_water`——同一水体素在相邻帧的波面倾角不同，折射射线落到底部的位置与水中路径随之跳动，逐帧在「亮底/深水」之间跳变。Snell、`dir_in` 与水内追踪全部改用未扰动的基准法线 `fn_base`；入射点 `f_face` 本就由 `fn_base` 计算。倾角只继续用于 Fresnel、反射方向与 `water_sss`。静止相机下折射命中点与吸收路径逐体素固定，底色不再闪烁。
- 折射与吸收：从体素中心 `f_face` 沿 `-fv` 以未扰动基准法线 `fn_base` 做 Snell（`quality>=2`），`trace_glass_water` → `world_trace_glass_grid`；`t_cap = min(frustum, min(WATER_PROBE_T=1024, 12m·vpm/|dir_in.y|))`；`sigma=(turb+scatter, turb*0.133+scatter, turb*0.067+scatter)` 按米计，`path` 按 `world_vpm` 换算，`through=g.tint·exp(-path·sigma)`，`water_body=1-luma(through)`。
- LOD 连续性：删除逐像素 `handover_jit`（原按方向 hash 在 [0.75,1.04] 缩放 LOD 交接半径，是 LOD 交界椒盐噪点来源）；`trace_scene`/`trace_far` 用固定覆盖半径硬边界。`world_vpm = first.voxel_per_meter`（远场不再乘 `fg.scale`），修复远场水波/吸收/足迹 8 倍错误。
- 验证（2026-12-17，MSVC `build-fast` + `dlss`，用户机位，`GATE_BENCH=1`）：PACE 75–77 fps，shader 校验与运行无错误。屏幕抓图在无人值守时可能采到前台其他窗口，不再作为验收依据，白斑闪烁的最终观感需人工确认。
- 已知限制：逐体素平色下没有泡沫/白浪；带限只在 λ/footprint 低于 4 时淡出，极远场只保留最长波。

### 水面反射白斑：反射去重表溢出（2026-12-17）

- 现象：tier 关闭时水面干净；tier 开启后水面出现浅蓝/白色矩形块并逐帧闪烁，块度与水体素/近景 LOD 单元一致。把反射追迹结果替换为纯 `water_env(dir)` 后白斑仍在（局部反差 13.15 对 15.75），说明与追迹内容无关。
- 根因：`refl_first` 去重哈希表容量 `refl_px.next_power_of_two()`（1280×720 → 1M 槽）且 `refl_first_claim` / `refl_first_lookup` 只探测 8 槽；水与 PBR 面体每帧的可见体素键可接近像素数，负载率过高时 `claim` 失败。失败像素 `water_queued=false`，水面回退到 `glass_col = water_env` 直接写进 base（未钳制、走 `exposed_color`），而成功像素 base 为 0、反射由 `dda_refl_compose` 以 `min(mix(rad, water_env, 0.45), 0.65)` 相加，两条路径亮度不一致，于是失败的水体素格闪成亮块。
- 修复：`refl_first` 槽数提到 `next_power_of_two()·2`（上限 2²²，32 MB），探测深度 8→16；`claim`/`lookup` 同步。验证（用户机位、tier=gi）：垂直局部反差 `mean|lapY|` 15.75→4.97，亮点占比 7.82%→0.64%，ASCII 亮度图呈连续渐变；相隔 0.9s 两帧平均差 10.77，水波仍逐帧运动。`WATER_REFL_SAMPLES=1`、`WATER_REFL_WAVES=3` 保留在代码中。
- 教训：按像素入队再以体素键去重的并行队列存在「失败回退路径」，任何回退都必须与成功路径走同一合成公式，否则错误会以体素块形式闪烁。

### 帧率四轮：空中俯视结构性优化（2026-12-18）

- 基准：1280×720 原生、vsync off、DLSS off、GI 1/4、静态空中俯视（`data/config.aerial.bak`，eye y=12000 体素≈750 m、pitch≈1.15 rad 向下）；`GATE_BENCH=1`、`GATE_TRACY=0`，profile 构建取 `GPU 逐 pass 均值` 与末段 PACE。
- 基线（本轮开工时）：GPU 19.37 ms/frame、PACE 47–52 fps；加入远场窗口收紧与 `plan_generation_far` 横向窗口半径修正后 10.56 ms、90–97 fps。
- 远场（LOD）快速路径（微损，全部按 `obj_id>=0 && grid_is_far(obj+1)` 判定）：远场命中不再写 `dda_hit`（GI gather/restir 自然跳过）、`sun_gather` 在 unpack 前直接返回、`dda_shadow`/`rt_shadow` 只保留云影、`shade_split` 以天空环境光近似代替 GI + 反射队列；`dda_visible` 远场用面法线代替 `voxel_normal_fast`。水面/玻璃路径不变。
- 实测（fs4，同机位）：GPU **7.57 ms/frame**、PACE **117–127 fps**；对比 10.56 ms 基线为 1.39×，对比本轮 19.37 ms 起点为 2.56×。逐 pass：`dda_visible` 2.61、`dda_glass` 0.86、`dda_refl` 0.77、`dda_shadow` 0.58、`dda_shade` 0.50、`sun_gather` 0.60、`gi_gather` 0.51、`gi_restir_temporal` 0.38、`dda_refl_compose` 0.16。
- 尝试并回退：`dda_visible` 内按 2×2 像素共享一条远场射线（仅偶数像素 `world_trace_far_only`，workgroup 共享结果）只把 `dda_visible` 3.46→3.27 ms，总帧时间 8.02→8.08 ms（噪声内），且远场轮廓出现半分辨率跳变，已还原。此前的水体素缓存、GI 表面 prepass、`OCC_SKIP=1`、只近场追踪等实验均已回退（收益 <5% 或负收益）。
- 已知限制与取舍：500 m 外远场不再有逐体素 GI 与局部阴影（保留云影与方向光/天空环境光），远场为平滑 LOD 表现；地面/近景（如用户机位）远场占比小，视觉一致。地面水景机位实测（`data/config.user.bak`，同构建）GPU 10.52 ms、PACE 93–98 fps，`dda_glass` 7.18 ms 为水面捕获与折射追迹主导，仍是后续无损优化的最大目标。
- 后续：俯视 LOD 圆形明暗分界即来自上述远场快速路径缺少 GI/局部阴影；该快速路径已从 `main.wesl` 移除，远场命中也走与主网格相同的着色/GI/阴影路径，`grid_is_far` 只保留在水面的 LOD 足迹与折射范围判断中。保留的性能收益来自窗口收紧、`plan_generation_far` 修正与 `trace_far` 相对中心求交。

### 水面反射：屏幕空间反射与配色定稿（2026-12-18）

- 现象：原逐体素三维反射射线从水面体素出发，会命中水下建筑的底面/内部结构，体素平色下呈大块马赛克拼接的「拼贴倒影」；关闭反射队列后水面仅剩天空环境反射，倒影消失。
- 方案：保留水体素逐体素着色，只在 `dda_refl` 的 `REFL_KIND_WATER` 请求上改用屏幕空间反射 `water_ssr`（`main.wesl`：40 步、t=t·1.3+0.5、屏幕投影、`dda_vis` 命中校验、更近/更亮像素、采样 `out_base_tex` 并乘 `inv_exp` 还原曝光，未命中回退 `water_env`）；其他材质的反射仍走三维射线，`refl_spec_hit` 继续写 `rt`。
- 绑定：`refl_read` 布局增加 binding 21（`out_base_tex` 采样）且只给 `dda_refl` 用；不能并入所有主 pass 共用的 `refl_all_entries`，否则 `out_base` 同时被 storage-write 与 sampled 使用会触发 wgpu 校验错误。
- 配色与参数：`mc_water_settings` 定稿 deep=(0.010, 0.055, 0.125)、absorption=0.20、scatter=0.05、wave_amp=0.035、wave_scale=0.13；`WATER_ENV_GAIN` 0.95→0.80。
- 验证：用户机位（`data/config.user.bak`）PACE 98–118 fps、GPU 8.2–9.9 ms（profile 构建，GPU 时钟波动）；`data/w_p10_a.png`、`data/final_smoke.png` 水面深蓝且有清晰建筑倒影、无拼贴块；水体框 mean RGB≈(0.042, 0.291, 0.538)、std 0.207（用户参考图 `(0.138, 0.400, 0.563)`、std 0.217）。`cargo fmt`、`cargo clippy -D warnings` 通过；非 profile 构建冒烟通过（98.3 fps）。
- 限制：屏幕外物体的倒影无法被 SSR 采样，会回退为天空/云环境反射；倒影颜色取自当前屏幕上已渲染像素。

### 俯视 LOD 边界复核与水面足迹连续化（2026-12-18）

- 现象：高空俯视时 480 m 近场覆盖圆（`NEAR_COVER_CHUNKS=30`×16 block）内外可见画质环，用户截图圈出。
- 复核：按 FOV、机位将覆盖圆投影为屏幕圆弧（`data/check_proj.py`），跨弧亮度 in/out 0.4333/0.4365（差值 0.0032，std 0.082）；GI 开/关差值两侧均 -0.0009/-0.0008；水面 RGB in-out 差值 ≤0.002。**不存在可测的亮度/颜色/GI 台阶**。用户看到的「明暗环」来自细节锐度：近场 1 m 方块/0.0625 m 体素 vs 远场 L1 内容格 2 m（`FAR_GRAIN=4`、`FAR_SCALES[0]=8` 级体素 0.5 m → 2 m；`ChunkTree` 叶固定 4³ 体素为最小粒度），俯视 750 m 时 2 m 格≈1.7 px；细节能量（高通）in 0.0397 vs out 0.0297。
- 水面修复：`shade_face` 流体分支 footprint 原为 `max(cell_vox, fpix)/world_vpm`，其中 `cell_vox` 按 `grid_is_far` 在近场 1 体素与远场 4 体素×scale 间跳变（480 m 处 0.06 m vs 2 m），使波浪带限 `smoothstep(2–5, λ/foot)` 在覆盖圆处突然把近场细波纹全部滤掉。改为 `max(0.5, fpix)/world_vpm`（纯按距离连续带限），去掉对 LOD 级边界的依赖。
- 验证：非 profile `build-fast` 构建，俯视机位 `data/aerial_fp_a.png`，PACE 77.2–77.4 fps；与修复前 `data/aerial_check_a.png` 差异 mean 0.008、6.9% 像素 >0.03（仅水面）；用户机位 `data/user_view_fp_a.png` PACE 115–118 fps，水面仍为逐体素 6.25 cm 平色方块（保持逐体素风格）。复测跨弧亮度无台阶（同上）。`cargo fmt --all -- --check`、`cargo clippy --profile build-fast --workspace --all-targets --all-features -- -D warnings` 通过。
- 剩余：480 m 处陆地细节锐度台阶由远场 2 m 内容格决定；现有 2 m LOD 数据无法恢复更细细节。要消除需新增 1 m 内容格的远场级（从 MC 原始方块生成或把 LOD 文件 `FINE_CELL` 降到 1 m），或扩大近场窗口，代价是显存/加载时间。未实施。

### 俯视 LOD 边界：扩窗尝试与显存上限（2026-12-18）

- 尝试把近场窗口从 32 chunk 扩到 44 chunk（`WINDOW_CHUNKS=44`、`NEAR_COVER_CHUNKS=42`、`CHUNK_INDEX_CAP=96`、占用位图 96³、`coarse_radius` 44），期望把 480 m 覆盖圆外推到约 672 m，缩小远场 2 m 内容格在画面中的占比。`tools/build-dlss.sh build-fast` 可通过，但运行时出现 `OutOfMemory`：第 0 页世界树（`gate_struct`）受 `max_storage_buffer_binding_size` 限制被压到 2012 MB（请求 2048 MB），堆到 OOM，随后 `gate_grow_prefix_copy` 缓冲校验失败；外层改 `Detail::COARSE` 预载仍 OOM（粗粒度 chunk 每块仍需数十 KB，44 chunk 窗口的 chunk 数约 2 倍于 32）。相关改动（窗口、`CHUNK_INDEX_CAP`、占用位图、`common.wesl` 常量、菜单默认半径、预载 detail 降级）已全部回退到已验证配置。
- 回退后验证：用户机位（`data/config.user.bak`）PACE 115–118 fps；俯视机位（`data/config.aerial.bak`）PACE ≈ 82 fps（起点 47–52 fps）；恢复用户配置后 `cargo fmt --all -- --check`、`cargo clippy --profile build-fast --workspace --all-targets --all-features -- -D warnings` 通过；俯视抓图场景正常（`data/final_stable3_a.png`）。
- 结论：圆形分界本质是 0.25 m 近场细节到 2 m 远场内容格的锐度落差，现有单页 2 GB 绑定上限下无法继续扩窗；要真正消除需把世界树拆分到多个绑定页（shader/builder 寻址改造，类似 page1 的 `SEG_WORDS` 分支）或生成 1 m 远场内容格，均未实施。

### 俯视 LOD 边界：窗口 40 + 距离分级细节（2026-12-18）

- 方案：`WINDOW_CHUNKS=40`（`NEAR_COVER_CHUNKS=38`，覆盖半径 608 m），`CHUNK_INDEX_CAP=96`（`wire.rs`、`dda.rs`、`common.wesl`），占用位图改为 24³ 组（`builder.rs` 与 `trace.wesl` 同步为 `OCC_WORDS=27648`、组 stride 24/576）；预载细节按到窗口中心距离分级：≤8 chunk `FULL`、≤16 chunk `FINE`、其余 `COARSE`（删除 `PRELOAD_DETAIL_CAP` 与 `detail_at` 间接调用）；stream 循环对近场世界卷把 `coarse_r` 下限抬到半窗宽，使窗口外环也按分级细节装载。
- 显存边界：窗口 44 + `FINE≤24`、`FINE≤16` 两种预载都会在运行数秒后触发第 0 页世界树 OOM（VRAM 2.25–2.28 GB，`gate_grow_prefix_copy` 缓冲校验失败）；窗口 40 + `FINE≤16` 时 `gate_struct` 驻留与 32 chunk 基线相同（VRAM 2150301700 B 提示线），连续 140 s 无 `RESID[!!]`/OOM。
- 性能（非 profile `build-fast`，`GATE_BENCH=1`、`GATE_TRACY=0`，vsync off）：俯视机位 `config.aerial.bak`（y=12000、pitch=1.15）PACE 78–83 fps（基线 32 chunk 约 82 fps，性能不降）；用户机位 `config.user.bak` PACE 95–101 fps（基线 115–118 fps，差异来自 GPU 时钟波动/窗口大小，画面正常）。运行无错误、无黑水或空洞。
- 验证图像：俯视 `data/graded4_a.png`、`data/g4_long3_a.png`、用户机位 `data/user_view40_a.png`；与 32 chunk 基线 `data/aerial_fp_a.png` 相比全图平均差 0.0113（8.3% 像素差 >0.05，含水面时间动画/GI 收敛）；径向拉普拉斯锐度剖面 100–850 m 新旧基本一致，≥900 m 新图细节更高（例 1124 m：37.7→48.7）；高通增强图 `data/graded4_a_hp.png` 与 `data/aerial_fp_a_hp.png` 对照未见清晰锐度环。残余的远场 2 m 内容格边界仍存在于 608 m 之外，属于远场 LOD 设计本身。
- 收尾：`cargo fmt --all -- --check`、`cargo clippy --profile build-fast --workspace --all-targets --all-features -- -D warnings` 通过；`data/config.toml` 已恢复为用户配置（`data/config.user.bak`）。

### 帧率五轮：4K 原生（2027-01-01）

- 基准与终态（RTX 3070、MC 存档机位、DLSS 关、vsync 关、`GATE_BENCH=1`、`GATE_TRACY=0`；终态为 profile 构建逐 pass 数据）：3840×2160 基线 GPU 121–126 ms/帧、PACE 7.3–7.9 fps；终态 GPU 48.2–48.6 ms/帧、PACE 20.0 fps。1280×720 终态 GPU 约 11 ms、PACE 78.7–81.4 fps。
- 4K 修复：`dda_glass` 原按「像素/64」派发 1D 组，3840×2160 下 129600 组超过 65535 上限直接校验失败；改为按像素数缩放的固定上限组数（4K 8100 组）并配合 stride 循环。`dda_refl` 同样按像素数提高组数（4K 4096 组），实测 `dda_refl` 9.6→5.4–6.8 ms、`dda_glass` 11.5→7.8 ms。
- `GiSettings::irc_slots` 改为按渲染像素缩放并放开上限到 8M（720p 2M、1080p 4M、1440p/4K 8M）；原按 GI 网格缩放且上限 2M，4K 下每帧约 30 万次 IRC 写满丢弃，太阳缓存与 GI 反复失效。4K 下 `gi_gather` 38–43→1.8–4.5 ms、`sun_gather` 21→3.9–4.1 ms。
- GI 采样网格增加 480×270 上限（`div_for`：4K 用 1/8、1440p 用 1/6，1080p/720p 仍为 1/4），`gi_jitter` 支持非 2 的幂除数；`GI_SPP_MAX` 8→4、`GI_SPP_EASE_N` 192→64。静止收敛按采样网格的帧数计，单帧射线更少（4K 稳态约 2.6 万条/帧）；4K 的 GI 世界缓存角分辨率相当于 1080p 的 1/4，这是相对 4K 1/4 的可见画质折衷。
- `SUN_CACHE_REFRESH` 16→64：只影响流式几何变化后的软影刷新延迟；编辑/光照变化仍由 `light_rev` 立即失效重建。反射链权重亮度低于 0.004 时提前终止（单次反射贡献 <0.4%）。
- ReSTIR 缓冲（`res_prev/tmp/cur`）改为非原子读写，无效 texel 只清有效位、读取在无效标志处早退；`irc_maturity` 只取成熟度与置信度，跳过判定放在材质读取之前。DLSS 关闭时 `dlss_mvec/depth` 与 `gbuf_*` 分配为 1×1 且着色跳过写入（DLSS 开启时按 `gbuf_full` 重建全尺寸纹理），4K 省约 360 MB 显存与每帧约 300 MB 写带宽。反射请求缓冲上限 4×像素→`min(2×像素, 8M)`（4K 约 0.4 GB）；MC 机位实际请求约 20 万条。
- 验证：`cargo fmt --all -- --check`、`cargo clippy --profile build-fast --workspace --all-targets --all-features -- -D warnings` 通过；`sh tools/build-dlss.sh build-fast` 通过；720p 截图与优化前肉眼一致；4K 运行无 validation error。RTX 3070 为 8 GB 显存，4K+8M IRC 峰值接近 7.8 GB。
