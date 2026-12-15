# 水物理存档（2026-12-14）

本目录保存本轮工作区中与"有限水/无限水逐体素模拟"相关的全部改动，供以后恢复或对照。存档时基线提交见 `base-commit.txt`。

## 内容

- `gate-water/`：`gate-water` crate 全量源码（不含 `target/`）。
- `water-sim-design.md`：设计文档（含 2026-12-09 之后的规则修订）。
- `water-sim-impl-plan.md`：实施计划与里程碑。
- `water-tracked.diff`：与水物理相关的已跟踪文件 diff（`gate-app/src/water.rs`、`scene.rs`、`gate-voxel` 的水相关 API、菜单/本地化、Cargo 清单）。
- `all-uncommitted.diff`：存档时工作区的完整未提交 diff（包含渲染性能优化等非水改动，便于整体回退）。
- `status.txt`：存档时 `git status --short`。

## 恢复

1. 复制 `gate-water/` 回仓库根目录，并在根 `Cargo.toml` 的 workspace members 中加入 `"gate-water"`、在 `gate-app/Cargo.toml` 中加入 `gate-water = { path = "../gate-water" }`。
2. 应用 `water-tracked.diff`：`git apply water-tracked.diff`（若只恢复水功能）。
3. 或应用 `all-uncommitted.diff` 回到存档时的完整工作区（会覆盖渲染性能改动，慎用）。
4. `cargo check --profile build-fast -p gate-app`，按 `water-sim-design.md` 的验收清单运行 `water_test` 场景。

## 说明

- 水模拟在 `gate-app` 中由菜单 `game/world/water` 开关控制，默认关闭。
- 渲染管线重构后，水模拟的 GPU 呈现依赖旧的 DDA 路径；若旧路径删除，水只保留 CPU 模拟与调试日志。
