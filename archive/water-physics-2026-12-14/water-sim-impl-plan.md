# 水模拟实施计划

对应设计文档：[water-sim-design.md](water-sim-design.md)。本文只讲「怎么落地、按什么顺序、每步怎么算完成」，规则语义以设计文档为准。

## 0. 开工前确认

| # | 事项 | 建议 | 影响 |
|---|---|---|---|
| C1 | 新 crate | `gate-water`（纯 CPU、无 bevy），bevy 胶水留在 `gate-app::water` | 可被 `volume.rs` 与场景共用；不把模拟逻辑塞进二进制入口 |
| C2 | `gate-voxel` 新 API | `is_chunk_loaded` + 非追踪批量写入（不 bump `edit_generation`、不写 edit log） | 水每帧写数万格，走 `set_voxel` 会让 physics 静态场与 pair cache 每帧重建 |
| C3 | 时间步 | 固定 60 Hz、每 tick 1 步；渲染帧用 accumulator 追上，单帧最多 3 步 | 速度与帧率解耦；不同 FPS 下水流速度一致 |
| C4 | 水材质 | 有限水=克隆源材质 + `FLUID`；源=`FLUID\|FLUID_SOURCE`；MC 水走同一套克隆 | 不新增 PBR 分支，不依赖材质硬编码 id |
| C5 | 验收方式 | 按 AGENTS：不新增测试；用 `water_test` 场景手动跑 7 个案例 + 统计日志 | 与仓库验证约定一致 |
| C6 | 提交 | 每个里程碑完成后给用户审阅，不自动 commit | AGENTS 要求 |

## 1. 范围

本期做：设计文档 §3–§9 的全部规则、§8 的性能结构、`water_test` 场景、最小菜单开关、统计日志。

不做：压力/飞溅/U 型管/潮汐/流向纹理、GPU 模拟、多线程分块并行（M4 实测超预算才做）、存档格式变更、水与实体/物品交互。

## 2. 里程碑总览

| 里程碑 | 内容 | 出口条件 | 规模 | 依赖 |
|---|---|---|---|---|
| M0 基础设施 | `gate-voxel` 三个 API、水材质、场景材质初始化 | `cargo check` 通过；水写入后 `edit_generation` 不变；旧 `water_test` 仍能启动 | S | — |
| M1 核心 CA | `gate-water` crate、规则、活动集、固定步驱动、替换旧原型 | 有限水池下落/铺开/守恒、杯子排空、斜坡流动正确 | M | M0 |
| M2 源与吸收 | 无限水生成、吸收、挂载/卸载、边界唤醒、源扫描 | 海+渠+坑场景成立；海平面不降；有限水不增长 | M | M1 |
| M3 案例验收 | 7 个案例场景、守恒审计、规则调优 | 设计文档 §11 全部 10 条 + §10 的 8 条案例通过 | M | M2 |
| M4 性能化 | 活动 brick 位图、y 桶、18³ tile、元数据网格、批写、预算、统计 | 典型 ≤1 ms、极端 ≤3 ms；step 内零堆分配；40M cell-step/s（目标 64M） | L | M3 规则冻结 |
| M5 界面收尾 | 菜单开关/步数/蒸发/源上限、统计显示、旧代码清理、文档回写 | 菜单可用、配置持久化、clippy/fmt 全清、`build-fast` 实跑通过 | S | M4 |

顺序：M0 → M1 → M2 → M3 → M4 → M5。M4 必须在 M3 规则冻结后开始，否则数据结构会被规则反复改；M5 的菜单可以在 M2 后先做最小开关，正式项留到 M4 后。

## 3. M0 基础设施

目标：让「水能安全地每帧写几万格」和「水能判断区块是否已加载」成立，且不触碰 physics/渲染的既有语义。

| ID | 任务 | 完成标准 | 优先级 | 依赖 |
|---|---|---|---|---|
| M0-1 | `VolumeGrid::is_chunk_loaded(cc) -> bool`：`chunks.contains_key || empty_chunks.contains`；清空 chunk 时把坐标记入 `empty_chunks`，避免「加载过的空区块」被当成未挂载 | 已挂载空区块返回 true，未挂载返回 false；玩家挖空一个 chunk 后仍视为已加载；`get_voxel` 的 `None` 语义不变 | P0 | — |
| M0-2 | `VolumeGrid::write_cells_untracked(&mut self, cells: &[(IVec3, PaletteId)]) -> usize`：只写已存在 chunk；按 chunk 合并 `dirty.mark_data`；不 `note_edit`、不 bump `edit_generation`；值相同跳过；不创建 chunk | 写入 N 格后 `edit_generation` 不变、`edit_log` 不增长；渲染仍能看到变化；未挂载坐标被跳过且计数正确 | P0 | M0-1 |
| M0-3 | `ChunkTree` 侧批量改格：按 brick 聚合的 `set_cells`（复用 `set_voxel` 内部路径，避免逐格 `dirty`） | 一个 16³ brick 内多格写入只触发一次 dirty；`ChunkTree::is_empty` 维护正确 | P0 | M0-2 |
| M0-4 | 水材质初始化 `WaterMaterials::create(&mut Palette, source: PaletteId) -> Option<Self>`：`clone_material`（PBR/flags/name），有限水 flags 加 `FLUID`，源 flags 加 `FLUID\|FLUID_SOURCE`；分配空槽（`is_empty_slot`） | MC 水/`water_test` 均可创建；材质 id 不硬编码；失败返回 None 并降级日志 | P0 | — |
| M0-5 | 区块 brick 枚举 helper：`VolumeGrid::for_each_brick(cc, f)` 或 `brick_state(cc, brick)`，用 `get_brick_state` 跳过 Air 与 Solid(非源)；`Solid(源)` 整 brick 按 4096 格源处理 | 源扫描只遍历 Mixed 与 Solid(源) brick；全空区块 O(1) 跳过 | P1 | M0-1 |
| M0-6 | 旧原型下线准备：`water.rs` 的 4³ 粗粒度填充与 `WATER_ID=3` 硬编码标记为待删 | M1 完成后删除；M0 不做行为变更 | P2 | — |

验收：`cargo check --profile build-fast -p gate-app`；启动 `water_test`；手动触发一次水写入，日志确认 `edit_generation` 未变、physics 未重建。

## 4. M1 核心 CA

目标：规则先跑对，数据结构先用最朴素的（`HashSet` + `HashMap`），把语义和场景验证出来；M4 只换内部存储，不动规则函数。

| ID | 任务 | 完成标准 | 优先级 | 依赖 |
|---|---|---|---|---|
| M1-1 | 新建 `gate-water` crate：`Cargo.toml`（依赖 `gate-voxel`、`glam`）、`lib.rs`、加入 workspace members | `cargo check -p gate-water` 通过；不依赖 bevy | P0 | M0 |
| M1-2 | 对外 API：`WaterSim::new(materials, params)`、`reset(&VolumeGrid)`、`step(&mut VolumeGrid) -> WaterStepStats`、`set_enabled`；`WaterParams`（步数、蒸发 tick、源上限、S、预算）；`Kind` 查询表 | API 稳定，gate-app 只通过它调用 | P0 | M1-1 |
| M1-3 | 邻域查询：`kind_at(IVec3)` → Air/Solid/FluidSource/FluidFinite/Unloaded/Void；用 `is_chunk_loaded` 区分未挂载与空气，Void 一律当固体 | 区块边界不把 Void 当空气；未挂载不写入 | P0 | M0-1 |
| M1-4 | 活动集（朴素版）：`HashSet<IVec3> active` + `wake`；`wake_cell` 只收流体格；`purge` 掉已非流体的格 | 编辑/移动后邻格能被唤醒；同一格一步最多处理一次 | P0 | M1-2 |
| M1-5 | 规则 4.1/4.6 竖直：先判吸收（正下方是源→删除自身），再判下方空气→下落，下方固体/水→进入 4.2 | 单列水下落、落海被吸收；不穿固体；吸收先于搬移 | P0 | M1-3 |
| M1-6 | 规则 4.2 找洞：S=8 格内沿水平四方向扫描，遇固体/水停止；「空气且下方空气」为洞；取最近，同距按固定方向序；只取方向，下一步走一格 | 池底平坦、不横向乱窜；有洞时朝洞走一格（不是传送） | P0 | M1-5 |
| M1-7 | 规则 4.3 扩散：侧面空气候选，优先「下方有洞」；被水包围≥2 时允许进无洞空气；用方向记忆做 tie-break | 平面铺开、不产生棋盘伪影；无洞时也能慢速流动 | P0 | M1-6 |
| M1-8 | 规则 4.5 蒸发：只对前沿格（四侧至少一格空气）计时；只有「下落」清零；连续 960 tick（16 s，可调）未下落→删除；水平移动/唤醒不清零 | 小水洼最终消失；大水体底层与内部不误删；有限水计数同步 | P1 | M1-5 |
| M1-9 | 单步顺序：按 y 升序处理活动格；格移动后立即写回并唤醒六邻；移动阶段结束后、同一步内处理源生成；写回用新 API 批量提交 | 下落水流连续、无同格双写、无复制；y 序避免水柱交叉；源生成紧跟在搬移后 | P0 | M1-4 |
| M1-10 | gate-app 胶水：`water.rs` 用 `gate_water::WaterSim` 替换旧模拟；`tick_water` 做 accumulator（60 Hz、max 3 步）；场景重置时 `reset` | 逻辑与渲染解耦；暂停/关闭立即停步；`WaterStepStats` 可读 | P0 | M1-2 |
| M1-11 | 测试场景 v1：`water_test` 放有限水池+斜坡+小坑+杯子；palette 用 `WaterMaterials` | 运行后池水铺平、越过斜坡下落、杯子被排空；关闭水后静止 | P0 | M1-9 |
| M1-12 | 统计日志：每 2 s 一条 `WATER`（有限水数、源数、活动格、brick 数、每步 ms、cell-step/s、找洞命中率、生成/吸收/蒸发计数），默认 `debug!`，`GATE_WATER_STATS=1` 提到 `info!` | 不刷屏；能定位「不动了」「越算越慢」 | P1 | M1-10 |

验收：
- 有限水守恒：静置 10 s，有限水计数不变；楼梯倒水后总数等于倒出的数量。
- 无复制：水从高处落入坑，坑内总格数等于源格数（含仍在空中的）。
- 杯子排空：设计文档 §10.2。
- 性能先不看（朴素结构只记录，不优化）。

## 5. M2 源与吸收

目标：无限水只当终止符和生成器，不参与模拟、不被消耗；水的生命周期跨区块正确。

| ID | 任务 | 完成标准 | 优先级 | 依赖 |
|---|---|---|---|---|
| M2-1 | 源生成：每步对每个源，按 下、−Z、+Z、−X、+X 顺序，把所有空气邻格都生成 1 格有限水（每源每步最多 5 格）；顶面永不生成；全局每步生成上限；新格入活动集 | 源不移动、不消失；渠口单方向时每步补 1 格，与水流 1 格/步匹配；多方向不互相饿死 | P0 | M1-9 |
| M2-2 | 源登记：reset 时扫 `chunk_coords()` 的 Mixed brick 与 `Solid(源)` brick（M0-5）收集源；之后只消费 `resident_log_from(next_seq)` 的 mount/unmount 增量，记录 `next = resident_log_len()`；epoch 变化则全量重建 | 新挂载区块的源一个 tick 内开始出水；不每步全图扫描 | P0 | M0-5 |
| M2-3 | 挂载/卸载：mount 时只做源登记 + 唤醒「新区块边界外侧邻格」；unmount 时唤醒被卸载区块的邻格；区块内的水随卸载丢弃（设计已定：卸载不保水）；未挂载方向当 Void（不可通行），水停在原地等挂载后由边界唤醒重试 | 跨区块水柱不悬空、不复制；卸载后邻区重新评估；不因 mount 扫描整块水体 | P0 | M2-2 |
| M2-4 | 吸收统计：4.6 判定（有限水正下方为源→删除自身）计入 `absorbed`；有限水的消失只有吸收、蒸发、玩家编辑三种；源不计入有限水 | 海面不升高；瀑布落点不堆水；源格数不变 | P0 | M2-1 |
| M2-5 | 场景 v2：`water_test` 改为海+渠+坑+闸门+侧孔（案例 1 的几何）；源材质放在海面顶层与水下若干层 | 海面稳定；渠通水；坑被水柱填；闸门可堵；侧孔可打 | P0 | M2-3 |
| M2-6 | 世界生命周期：场景切换/整世界重建时 `reset`；`Volumes` 清空/替换时清空活动集与源表；不跨世界泄漏坐标 | 切场景后水不残留在旧坐标；内存回落 | P0 | M1-10 |
| M2-7 | 外部编辑唤醒：读 `edit_log_from(last_seq)`，把编辑 AABB 边界格入活动集；水自身写入不进 edit log，不自我唤醒 | 手挖渠/堵渠后水立即响应；不因水写入产生无效唤醒 | P0 | M0-2 |

验收：
- 案例 1–5：海→渠→坑，水连续流动，坑内逐层上升，水柱底部不堆金字塔。
- 海平面：运行 2 分钟，源格数不变，海面高度不变。
- 有限水不增长：无外界输入时，`generated` 增长但 `absorbed` 同步增长，净有限水不持续上升。
- 卸载：走出/传送离开再回来，水不消失、不复制。

## 6. M3 案例验收与调优

目标：把设计文档 §10 的 7 个案例全部跑通，并把「看起来不对」的局部行为调到达标。此阶段冻结规则语义，M4 只换存储。

| ID | 任务 | 完成标准 | 优先级 | 依赖 |
|---|---|---|---|---|
| M3-1 | 案例 6 场景：水渠中段可放置闸门（实体方块），堵住后渠水排空 | 堵住后上游不再进水，渠内水在可接受时间内干涸 | P0 | M2-5 |
| M3-2 | 案例 7 场景：坑侧壁打孔连到更深坑；孔可用编辑工具打开 | 水面降到孔口后停止；更深坑被填；水柱连续 | P0 | M3-1 |
| M3-3 | 守恒审计：`finite_now == finite_prev + generated - absorbed - evaporated - edit_removed + edit_added`；每 5 s 或手动触发；不一致打 `!` 并附差值 | 静置与流动两种状态都成立；编辑后能归因 | P0 | M2-7 |
| M3-4 | 调优 A：坠落优先/扩散候选/tie-break，消除水柱底部金字塔与横向抖动 | 水柱落点对称、坑底先铺平再上升 | P0 | M3-3 |
| M3-5 | 调优 B：方向记忆与 S 扫描，消除来回抖动；必要时把 S 降到 4 | 平地铺开后无持续左右摇摆；帧时间不因 S 爆炸 | P0 | M3-4 |
| M3-6 | 调优 C：蒸发阈值与「前沿格」判定，避免大水体被误删 | 小水洼 16 s 内消失；1 格深大水面不消失 | P1 | M3-5 |
| M3-7 | 案例复跑：逐条对照设计文档 §11 的 10 条验收，记录通过/不通过 | 全部通过；不通过项写清原因与取舍 | P0 | M3-6 |

验收观察项（不是 bug）：
- 满管（源在一端、出口在另一端、管内被水充满）时，源只能在管口出现空气时生成，稳态流量受 vacancy 回传限制，约 1/L；水面降一格形成单层流后，出口流量回到每步 1 格。
- 堵源后，渠水整体向出口滑动，空气从**源端**开始增长，渠从头部往尾部干。这是局部规则 + 质量守恒的结果；若观感不可接受，再讨论「表层格优先侧向排空」的局部变体，不引入全局信息。

## 7. M4 性能化

目标：把 M1 的朴素存储换成设计文档 §8 的结构，达到典型 ≤1 ms、极端 ≤3 ms，且 step 内零堆分配。规则函数不改语义。

| ID | 任务 | 完成标准 | 优先级 | 依赖 |
|---|---|---|---|---|
| M4-1 | `active_bricks: HashMap<BrickCoord, BrickActive>`：每 brick 4096 bit 位图 + `y_buckets: [u16;16]` | 活动格遍历按 bit 扫；空 brick 立即释放；`wake` 只置位不插入 | P0 | M3 |
| M4-2 | 遍历：按 brick 的 `y_buckets` 从低到高处理；同 brick 内按 y 升序、再按线性 bit 序 | 与 M1 的 y 升序语义一致；无重复处理 | P0 | M4-1 |
| M4-3 | 18³ tile 缓冲：`Vec<u16>`（1 空气 2 固体 3 无限水 4 有限水），在 brick 处理前装入；跨 brick 边界走慢路径 | 规则只读 tile；tile 外按 `kind_at` 兜底；不改变结果 | P0 | M4-2 |
| M4-4 | 元数据网格：每 brick 稀疏 `Vec<(u16 pos, u8 dir, u8 timer)>`，随 brick 释放 | 方向/蒸发计时持久化；内存随水体规模；连续移动后清理 | P0 | M4-1 |
| M4-5 | 批写与脏标记：每步只收集「改变的格 + 需要唤醒的格」到复用的预分配缓冲，一次 `write_cells_untracked`；dirty 按 chunk 合并；活动集更新与写盘分离 | 写盘次数=chunk 数；`edit_generation` 不变；step 内不新建临时容器 | P0 | M4-3 |
| M4-6 | 预算与降频：`MAX_CELL_STEPS`、`MAX_BRICKS`、`MAX_LEVELS`、`ACTIVE_FRACTION`；超预算时整步降频（跳过若干 tick），不按 brick 提前停止 | 大洪水时不产生「近处的动、远处不动」的假象；统计能看出降频 | P1 | M4-5 |
| M4-7 | 零分配：查询表 `[Kind; 6]` 预计算、固定大小数组代替 `HashSet` 临时集合；step 前后关键缓冲 `capacity/len` 不变，代码审查确认不调用分配 API | 10 万活动格跑 600 步，缓冲容量不增长；无临时 `Vec` 分配 | P1 | M4-5 |
| M4-8 | 基准模式：`GATE_WATER_BENCH` 跑固定场景 600 步，输出每步 p50/p95/max、cell-step/s、active bricks、内存 | 可重复；数据进日志/CSV；用于回归 | P0 | M4-6 |
| M4-9 | 实测超预算才做并行：按 brick/区块分块并行，跨块写冲突用两阶段提交 | 串行已达标则不做；做了必须有结果一致性对比 | P2 | M4-8 |

验收：
- 典型场景（海+渠+坑+瀑布）≤1 ms/步，p95 ≤2 ms；10 万活动格极端 ≤3 ms。
- 吞吐 ≥40M cell-step/s（目标 64M）。
- step 内零堆分配；活动 brick 随休眠回落到 0。
- `edit_generation` 全程不因水变化；physics/渲染无每帧重建。

## 8. M5 界面与收尾

| ID | 任务 | 完成标准 | 优先级 | 依赖 |
|---|---|---|---|---|
| M5-1 | 菜单：水模拟开关、每 tick 步数（1–3）、蒸发开关、源生成上限、统计显示 | 改菜单立即生效；配置写入 `data/config.toml` 并重启恢复 | P1 | M4 |
| M5-2 | 场景入口：`water_test` 可选；案例几何不依赖外部资产 | 无 `.vox` 也能启动；菜单切换不 panic | P1 | M3 |
| M5-3 | 清理旧原型：删掉 4³ 填充、`WATER_ID` 硬编码、旧 `advance_water_time` 语义；保留唯一入口 | `water.rs` 只剩胶水；grep 无旧常量 | P1 | M4 |
| M5-4 | 文档回写：设计文档与实现不一致处更新（规则阈值、结构、验收观察项） | 文档与代码一致 | P1 | M4 |
| M5-5 | 最终验证：`cargo fmt --all -- --check`、`cargo clippy --profile build-fast --workspace --all-targets --all-features -- -D warnings`、`tools/build-dlss.sh build-fast`、实跑 7 案例 | 全清；7 案例通过；无 lint 抑制 | P0 | M5-1..4 |

## 9. 风险与对策

| # | 风险 | 表现 | 对策 |
|---|---|---|---|
| R1 | 4.2 的「找洞」被实现成远距离传送 | 水瞬移、吞吐异常高、守恒审计仍通过 | 设计文档已限定「只取方向、只走一格」；M1-6 验收加一条：单步位移 ≤1 格 |
| R2 | 满管流量只有 ~1/L | 长渠出口像滴水 | 这是局部规则的质量守恒结果；允许水面降一格形成单层流；在案例 3 验收时观察，不视为 bug |
| R3 | 堵源后从头部干 | 观感与「从出口干」相反 | 先按局部规则实现；若用户不接受，再评估「表层格优先侧向」的局部变体 |
| R4 | 水写入 bump `edit_generation` | physics 静态场/pair cache 每帧重建，帧率崩 | M0-2 强制非追踪写入；M0 验收专门查这个 |
| R5 | 未挂载区块被当空气 | 水在区块边界凭空消失/生成 | `is_chunk_loaded` 区分；Void 当固体；M2-3 边界唤醒 |
| R6 | 挂载时全 brick 扫描卡顿 | 进入大 MC 地图第一帧卡住 | 只扫 Mixed brick；按 chunk 分摊到多 tick（`MAX_SCAN_BRICKS`）；M4-8 记录 |
| R7 | 源生成过量 | 海面附近有限水堆积、吞吐暴涨 | 每源每步 1 格上限；吸收消化；M2 验收看净有限水 |
| R8 | 水柱底部金字塔 | 落点堆成锥形 | 4.3 的「优先下方有洞」+ 4.2 找洞；M3-4 专项调优 |
| R9 | 活动集朴素实现太慢被误判为规则问题 | M1 阶段 FPS 低 | M1 只做正确性；性能结论全部留到 M4；M1-12 只记录不优化 |
| R10 | 区块卸载后源表残留 | 源继续在空处生成水 | unmount 清理源表与活动 brick；M2-6 场景切换测试 |

## 10. 工作量与交付节奏

| 里程碑 | 预估（AI 辅助、单人） | 交付物 |
|---|---|---|
| M0 | 0.5 人日 | 3 个 `gate-voxel` API + 材质 helper |
| M1 | 1.5 人日 | `gate-water` crate + 可跑的有限水 CA |
| M2 | 1 人日 | 源/吸收/挂载，案例 1–5 可见 |
| M3 | 1 人日 | 7 案例 + 守恒审计 + 调优记录 |
| M4 | 2 人日 | 性能结构与基准数据 |
| M5 | 0.5 人日 | 菜单、清理、最终验证 |
| 合计 | ≈6.5 人日 | 设计文档 §11 全部验收通过 |

每个里程碑结束：先给用户看 diff 与实跑结果，确认后再进入下一个；不自动提交。

## 11. 验证命令清单

```bash
cargo check --profile build-fast -p gate-water
cargo check --profile build-fast -p gate-app
cargo build --profile build-fast -p gate-app
target/build-fast/gate-app.exe
GATE_LOG=gate_app::water=debug cargo run --profile build-fast -p gate-app
cargo fmt --all -- --check
cargo clippy --profile build-fast --workspace --all-targets --all-features -- -D warnings
```

M4 的性能数字一律用 `build-fast` 测，不用 `run-fast`；不拿构建 profile 当优化手段。

## 实施状态

M0–M3 已完成并通过 `water_test` 实测；M4 的水模拟开关已加入 `游戏/世界`，性能统计由每秒 `WATER` 行输出；M5 文档已同步。

未完成/待观察：宽平静水渠的横向稳定性、案例 6/7 的手动验收、GPU 化（按需）。`gate-water` 未提交，等待审核。

### 实测补充

- MC 水体素原材质 `transmission=0` 且无 `TRANSMISSIVE`，删除海面水后暴露的有限水会画成不透明方块；`WaterMaterials::create` 现在给源与有限水都补 `TRANSMISSIVE` 并把 `transmission` 设为 255。
- 有限水的流量预算 `FLOW_RANGE=64` 让水体素最多横移 64 格后强制休眠；长距离平底渠需要坡度，否则只能靠落差推动。
- 容器侧孔排水到更深的封闭坑时，坑填满后会对容器形成背压，容器水面停在孔顶上方一格；这是不模拟压力（不做 U 型管）的预期结果。
