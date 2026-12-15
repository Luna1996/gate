use bevy::prelude::*;
use gate_render::VoxelScene;
use gate_voxel::{PaletteId, VolumeGrid, WaterMaterials};

pub use gate_water::{WaterParams, WaterStepStats};

pub const WATER_ID: PaletteId = PaletteId(3);
pub const SOURCE_ID: PaletteId = PaletteId(4);

#[derive(Resource)]
pub struct WaterSim {
  inner: gate_water::WaterSim,
  acc: f32,
  timer: f32,
  stats: WaterStepStats,
  pending_source: Option<PaletteId>,
}

impl Default for WaterSim {
  fn default() -> Self {
    Self {
      inner: gate_water::WaterSim::new(None, WaterParams::default()),
      acc: 0.0,
      timer: 0.0,
      stats: WaterStepStats::default(),
      pending_source: None,
    }
  }
}

impl WaterSim {
  pub fn configure(&mut self, grid: &mut VolumeGrid, source: Option<PaletteId>) {
    self.pending_source = source;
    let materials = source.and_then(|id| WaterMaterials::create(grid.palette_mut(), id));
    if source.is_some() && materials.is_none() {
      let occupied = (1..=u16::MAX).filter(|i| grid.palette().occupied(PaletteId(*i))).count();
      bevy::log::warn!(
        "WATER 材质克隆失败：palette 无空槽 → 关闭模拟 occupied={occupied} source={source:?}"
      );
    }
    self.inner = gate_water::WaterSim::new(materials, *self.inner.params());
    self.acc = 0.0;
  }

  pub fn set_enabled(&mut self, enabled: bool) {
    self.inner.set_enabled(enabled);
  }

  pub fn configure_ids(&mut self, materials: WaterMaterials) {
    self.pending_source = None;
    self.inner = gate_water::WaterSim::new(Some(materials), *self.inner.params());
    self.inner.set_scan_sources(true);
    self.acc = 0.0;
  }

  pub fn reset(&mut self, grid: &VolumeGrid) {
    self.inner.reset(grid);
    bevy::log::info!(
      "WATER 启动：enabled={} finite={} active={}",
      self.inner.enabled(),
      self.inner.finite_count(),
      self.inner.active_cells()
    );
  }
}

pub fn tick_water(
  time: Res<Time>,
  mut scene: Option<ResMut<VoxelScene>>,
  mut water: ResMut<WaterSim>,
) {
  if !water.inner.enabled() {
    let Some(source) = water.pending_source else {
      return;
    };
    let Some(scene) = scene.as_mut() else {
      return;
    };
    if !scene.volumes.main().palette().occupied(source) {
      return;
    }
    water.configure(scene.volumes.main_mut(), Some(source));
    water.reset(scene.volumes.main());
    if !water.inner.enabled() {
      return;
    }
  }
  let Some(scene) = scene.as_mut() else {
    return;
  };
  let params = *water.inner.params();
  let dt = time.delta_secs().min(0.1);
  water.acc =
    (water.acc + dt * params.steps_per_second).min(params.max_steps_per_frame as f32 + 1.0);
  let steps = water.acc.floor() as u32;
  water.acc -= steps as f32;
  if steps == 0 {
    return;
  }
  let grid = scene.volumes.main_mut();
  let t_s = std::time::Instant::now();
  water.inner.sync(grid);
  water.stats.sync_ms += t_s.elapsed().as_secs_f32() * 1000.0;
  for _ in 0..steps {
    let t0 = std::time::Instant::now();
    let st = water.inner.step(grid);
    let elapsed = t0.elapsed().as_secs_f32() * 1000.0;
    water.stats.step_ms += elapsed;
    water.stats.step_ms_max = water.stats.step_ms_max.max(elapsed);
    water.stats.steps += 1;
    water.stats.audit_delta = water.stats.audit_delta.max(st.audit_delta.abs());
    water.stats.active_cells = water.stats.active_cells.max(st.active_cells);
    water.stats.active_sources = water.stats.active_sources.max(st.active_sources);
    water.stats.active_bricks = water.stats.active_bricks.max(st.active_bricks);
    water.stats.moved += st.moved;
    water.stats.fell += st.fell;
    water.stats.slid += st.slid;
    water.stats.slept += st.slept;
    water.stats.evaporated += st.evaporated;
    water.stats.absorbed += st.absorbed;
    water.stats.generated += st.generated;
    water.stats.find_hits += st.find_hits;
    water.stats.slide_drop += st.slide_drop;
    water.stats.slide_pull += st.slide_pull;
    water.stats.slide_splash += st.slide_splash;
    water.stats.stale_moves += st.stale_moves;
    water.stats.dup_from += st.dup_from;
    water.stats.budget_hit |= st.budget_hit;
    water.stats.finite = st.finite;
  }
  water.timer += dt;
  if water.timer >= 1.0 {
    water.timer = 0.0;
    let t_r = std::time::Instant::now();
    let recount = if std::env::var_os("GATE_WATER_RECOUNT").is_some() {
      water.inner.count_finite(grid)
    } else {
      water.stats.finite
    };
    let recount_ms = t_r.elapsed().as_secs_f32() * 1000.0;
    let stats = water.stats;
    water.stats = WaterStepStats::default();
    bevy::log::debug!(
      "WATER cells={} bricks={} sources={} moved={} fell={} slid={} drop={} pull={} splash={} slept={} gen={} evap={} absorb={} filled={} find={} stale={} dup={} finite={} recount={} hit={} ms={:.2} max={:.2} audit={} rc_ms={:.1} sync={:.1}",
      stats.active_cells,
      stats.active_bricks,
      stats.active_sources,
      stats.moved,
      stats.fell,
      stats.slid,
      stats.slide_drop,
      stats.slide_pull,
      stats.slide_splash,
      stats.slept,
      stats.generated,
      stats.evaporated,
      stats.absorbed,
      stats.filled,
      stats.find_hits,
      stats.stale_moves,
      stats.dup_from,
      stats.finite,
      recount,
      stats.budget_hit,
      if stats.steps == 0 { 0.0 } else { stats.step_ms / stats.steps as f32 },
      stats.step_ms_max,
      stats.audit_delta,
      recount_ms,
      stats.sync_ms,
    );
  }
}

pub fn advance_water_time(time: Res<Time>, mut settings: ResMut<gate_render::WaterSettings>) {
  settings.time += time.delta_secs();
}
