use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use gate_voxel::{
  BrickState, CHUNK_SIZE, ChunkCoord, PaletteFlags, PaletteId, VolumeGrid, VoxelCoord,
  WaterMaterials,
};
use glam::IVec3;

#[derive(Default)]
struct FastHasher(u64);

impl Hasher for FastHasher {
  fn write(&mut self, bytes: &[u8]) {
    for &b in bytes {
      self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
    }
  }

  fn write_i32(&mut self, i: i32) {
    self.0 = (self.0 ^ u64::from(i as u32)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
  }

  fn finish(&self) -> u64 {
    self.0
  }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<FastHasher>>;

const BRICK: i32 = 16;
const BRICK_MASK: i32 = BRICK - 1;
const BRICK_SHIFT: i32 = 4;
const BRICK_VOXELS: u32 = 64;
const WORDS: usize = 64;
const FLOW_RANGE: u8 = 64;
const HORIZ: [IVec3; 4] = [IVec3::NEG_X, IVec3::X, IVec3::NEG_Z, IVec3::Z];
const SOURCE_DIRS: [IVec3; 5] = [IVec3::NEG_Y, IVec3::NEG_Z, IVec3::Z, IVec3::NEG_X, IVec3::X];
const NEIGHBORS: [IVec3; 6] =
  [IVec3::Y, IVec3::NEG_Y, IVec3::X, IVec3::NEG_X, IVec3::Z, IVec3::NEG_Z];
const RULE_ORIGINS: [IVec3; 4] =
  [IVec3::ZERO, IVec3::new(-1, 0, 0), IVec3::new(0, 0, -1), IVec3::new(-1, 0, -1)];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
  Air,
  Solid,
  Finite,
  Source,
  Void,
}

#[derive(Clone, Copy, Debug)]
pub struct WaterParams {
  pub steps_per_second: f32,
  pub max_steps_per_frame: u32,
  pub find_hole: i32,
  pub evaporate_steps: u32,
  pub max_generated_per_step: u32,
  pub max_cell_steps: u32,
  pub max_scan_bricks: u32,
  pub max_edit_cells: u32,
  pub max_sources_per_step: u32,
  pub max_scan_chunks_per_sync: u32,
  pub max_rule_fills_per_step: u32,
}

impl Default for WaterParams {
  fn default() -> Self {
    Self {
      steps_per_second: 180.0,
      max_steps_per_frame: 3,
      find_hole: 8,
      evaporate_steps: 2880,
      max_generated_per_step: 64,
      max_cell_steps: 200_000,
      max_scan_bricks: 8192,
      max_edit_cells: 1_000_000,
      max_sources_per_step: 4096,
      max_scan_chunks_per_sync: 1,
      max_rule_fills_per_step: 1024,
    }
  }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct WaterStepStats {
  pub active_cells: u32,
  pub active_sources: u32,
  pub active_bricks: u32,
  pub moved: u32,
  pub fell: u32,
  pub slid: u32,
  pub slept: u32,
  pub evaporated: u32,
  pub absorbed: u32,
  pub generated: u32,
  pub find_hits: u32,
  pub slide_drop: u32,
  pub slide_pull: u32,
  pub slide_splash: u32,
  pub stale_moves: u32,
  pub dup_from: u32,
  pub budget_hit: bool,
  pub finite: u64,
  pub audit_delta: i64,
  pub step_ms: f32,
  pub step_ms_max: f32,
  pub sync_ms: f32,
  pub steps: u32,
  pub filled: u32,
}

#[derive(Clone)]
struct BrickActive {
  cur: [u64; WORDS],
  next: [u64; WORDS],
  count: u16,
}

impl BrickActive {
  fn new() -> Self {
    Self { cur: [0; WORDS], next: [0; WORDS], count: 0 }
  }

  fn set_next(&mut self, bit: u16) {
    self.next[(bit >> 6) as usize] |= 1u64 << (bit & 63);
  }

  fn merge_next(&mut self) {
    for i in 0..WORDS {
      let w = self.next[i];
      if w != 0 {
        let added = w & !self.cur[i];
        self.cur[i] |= w;
        self.count += added.count_ones() as u16;
        self.next[i] = 0;
      }
    }
  }

  fn pop(&mut self) -> Option<u16> {
    for (i, word) in self.cur.iter_mut().enumerate() {
      if *word != 0 {
        let bit = word.trailing_zeros() as u16;
        *word &= *word - 1;
        self.count -= 1;
        return Some((i as u16) << 6 | bit);
      }
    }
    None
  }

  fn empty(&self) -> bool {
    self.count == 0 && self.next.iter().all(|&w| w == 0)
  }
}

#[derive(Clone, Copy)]
struct CellMeta {
  level: u8,
  moved: bool,
  stale: u16,
  stamp: u32,
}

impl Default for CellMeta {
  fn default() -> Self {
    Self { level: FLOW_RANGE, moved: false, stale: 0, stamp: 0 }
  }
}

pub struct WaterSim {
  materials: Option<WaterMaterials>,
  params: WaterParams,
  enabled: bool,
  bricks: FastMap<IVec3, BrickActive>,
  brick_order: Vec<IVec3>,
  sources: FastSet<IVec3>,
  water_chunks: FastSet<ChunkCoord>,
  source_order: Vec<IVec3>,
  source_cursor: usize,
  next_sources: FastSet<IVec3>,
  rule_queue: FastSet<IVec3>,
  meta: FastMap<IVec3, CellMeta>,
  waiting: FastMap<ChunkCoord, FastSet<IVec3>>,
  pending_chunks: Vec<ChunkCoord>,
  scan_bricks: Vec<(IVec3, BrickState)>,
  scan_sources: bool,
  finite_count: u64,
  edit_cursor: u64,
  resident_cursor: usize,
  resident_epoch: u64,
  tick: u32,
}

impl WaterSim {
  pub fn new(materials: Option<WaterMaterials>, params: WaterParams) -> Self {
    Self {
      enabled: materials.is_some(),
      materials,
      params,
      bricks: FastMap::default(),
      brick_order: Vec::new(),
      sources: FastSet::default(),
      water_chunks: FastSet::default(),
      source_order: Vec::new(),
      source_cursor: 0,
      next_sources: FastSet::default(),
      rule_queue: FastSet::default(),
      meta: FastMap::default(),
      waiting: FastMap::default(),
      pending_chunks: Vec::new(),
      scan_bricks: Vec::new(),
      scan_sources: false,
      finite_count: 0,
      edit_cursor: 0,
      resident_cursor: 0,
      resident_epoch: 0,
      tick: 0,
    }
  }

  pub fn materials(&self) -> Option<WaterMaterials> {
    self.materials
  }

  pub fn enabled(&self) -> bool {
    self.enabled
  }

  pub fn set_enabled(&mut self, enabled: bool) {
    self.enabled = enabled && self.materials.is_some();
  }

  pub fn set_scan_sources(&mut self, on: bool) {
    self.scan_sources = on;
  }

  pub fn params(&self) -> &WaterParams {
    &self.params
  }

  pub fn params_mut(&mut self) -> &mut WaterParams {
    &mut self.params
  }

  pub fn finite_count(&self) -> u64 {
    self.finite_count
  }

  pub fn active_cells(&self) -> u32 {
    self
      .bricks
      .values()
      .map(|b| b.count as u32 + b.next.iter().map(|w| w.count_ones()).sum::<u32>())
      .sum()
  }

  pub fn reset(&mut self, grid: &VolumeGrid) {
    self.bricks = FastMap::default();
    self.brick_order = Vec::new();
    self.sources = FastSet::default();
    self.water_chunks = FastSet::default();
    self.source_order = Vec::new();
    self.source_cursor = 0;
    self.next_sources = FastSet::default();
    self.rule_queue.clear();
    self.meta = FastMap::default();
    self.waiting = FastMap::default();
    self.pending_chunks = Vec::new();
    self.scan_bricks = Vec::new();
    self.finite_count = 0;
    self.edit_cursor = grid.edit_log_seq();
    self.resident_cursor = grid.resident_log_len();
    self.resident_epoch = grid.resident_log_epoch();
    if self.materials.is_none() {
      return;
    }
    if self.scan_sources {
      self.pending_chunks.extend(grid.chunk_coords());
    }
  }

  pub fn step(&mut self, grid: &mut VolumeGrid) -> WaterStepStats {
    let mut st = WaterStepStats::default();
    if !self.enabled || self.materials.is_none() {
      return st;
    }
    self.begin_step();
    let prev_finite = self.finite_count;
    st.active_cells = self.active_cells();
    st.active_sources = self.sources.len() as u32;
    st.active_bricks = self.brick_order.len() as u32;
    let max = self.params.max_cell_steps;
    let mut processed = 0u32;
    'outer: for i in 0..self.brick_order.len() {
      let brick = self.brick_order[i];
      while let Some(bits) = self.bricks.get_mut(&brick).and_then(BrickActive::pop) {
        if processed >= max {
          st.budget_hit = true;
          break 'outer;
        }
        processed += 1;
        let p = brick * BRICK + decode(bits);
        self.step_cell(grid, p, &mut st);
      }
    }

    self.apply_source_rule(grid, &mut st);
    self.step_sources(grid, &mut st);
    self.bricks.retain(|_, b| !b.empty());
    st.finite = self.finite_count;
    let expected = prev_finite as i64 + i64::from(st.generated)
      - i64::from(st.absorbed)
      - i64::from(st.evaporated);
    st.audit_delta = self.finite_count as i64 - expected;
    st
  }

  pub fn sync(&mut self, grid: &VolumeGrid) {
    if self.materials.is_none() {
      return;
    }
    let epoch = grid.resident_log_epoch();
    if epoch != self.resident_epoch {
      self.resident_epoch = epoch;
      self.resident_cursor = 0;
    }
    let changes = grid.resident_log_from(self.resident_cursor).to_vec();
    self.resident_cursor = grid.resident_log_len();
    for change in changes {
      if change.mounted {
        if self.scan_sources || self.water_chunks.contains(&change.c) {
          self.pending_chunks.push(change.c);
        }
        if let Some(cells) = self.waiting.remove(&change.c) {
          for p in cells {
            self.wake(grid, p);
          }
        }
      } else {
        self.drop_chunk(change.c);
      }
    }
    let scan_budget = self.params.max_scan_chunks_per_sync as usize;
    for _ in 0..scan_budget {
      let Some(cc) = self.pending_chunks.pop() else {
        break;
      };
      if grid.is_chunk_loaded(cc) {
        self.scan_chunk(grid, cc);
      }
    }
    let seq = grid.edit_log_seq();
    if seq != self.edit_cursor {
      let edits = grid.edits_since(self.edit_cursor).collect::<Vec<_>>();
      self.edit_cursor = seq;
      for (lo, hi) in edits {
        self.wake_edits(grid, lo, hi);
      }
    }
  }
  pub fn count_finite(&self, grid: &VolumeGrid) -> u64 {
    let Some(materials) = self.materials else {
      return 0;
    };
    let mut count = 0u64;
    for cc in grid.chunk_coords() {
      grid.for_each_brick(cc, |origin, state| match state {
        BrickState::Solid(id) => {
          if self.is_finite(grid, id, materials) {
            count += BRICK_VOXELS as u64;
          }
        }
        BrickState::Mixed => {
          for y in 0..BRICK {
            for z in 0..BRICK {
              for x in 0..BRICK {
                let p = origin + IVec3::new(x, y, z);
                if let Some(id) = grid.get_voxel(VoxelCoord::from_ivec3(p))
                  && self.is_finite(grid, id, materials)
                {
                  count += 1;
                }
              }
            }
          }
        }
        BrickState::Air => {}
      });
    }
    count
  }

  fn is_finite(&self, _grid: &VolumeGrid, id: PaletteId, materials: WaterMaterials) -> bool {
    id == materials.finite
  }

  fn begin_step(&mut self) {
    self.tick = self.tick.wrapping_add(1);
    self.brick_order.clear();
    for (&brick, state) in self.bricks.iter_mut() {
      state.merge_next();
      if state.count > 0 {
        self.brick_order.push(brick);
      }
    }
    self.brick_order.sort_unstable_by_key(|b| (b.y, b.x, b.z));
  }

  fn step_cell(&mut self, grid: &mut VolumeGrid, p: IVec3, st: &mut WaterStepStats) {
    let mut meta = match self.meta.get_mut(&p) {
      Some(m) => {
        if m.stamp == self.tick {
          return;
        }
        m.stamp = self.tick;
        *m
      }
      None => CellMeta::default(),
    };
    if self.kind(grid, p) != Kind::Finite {
      self.meta.remove(&p);
      return;
    }
    let below = p + IVec3::NEG_Y;
    match self.kind(grid, below) {
      Kind::Source => {
        self.erase(grid, p);
        st.absorbed += 1;
        self.wake_around(grid, p);
        self.next_sources.insert(below);
        return;
      }
      Kind::Void => {
        self.note_void(p, below);
        self.meta.remove(&p);
        return;
      }
      Kind::Air => {
        if self.apply_move(grid, p, below, true, st) {
          st.fell += 1;
          st.moved += 1;
        } else {
          self.meta.remove(&p);
        }
        return;
      }
      _ => {}
    }

    if meta.moved {
      meta.stale = meta.stale.saturating_add(1);
    }
    if meta.moved && u32::from(meta.stale) >= self.params.evaporate_steps && self.isolated(grid, p)
    {
      self.erase(grid, p);
      st.evaporated += 1;
      return;
    }

    let mut open = false;
    for d in HORIZ {
      if self.kind(grid, p + d) == Kind::Air {
        open = true;
        break;
      }
    }
    if !open {
      st.slept += 1;
      return;
    }

    if let Some(dir) = self.slide_dir(grid, p, meta.level) {
      let to = p + HORIZ[dir];
      let drop = self.kind(grid, to + IVec3::NEG_Y) == Kind::Air;
      if self.apply_move(grid, p, to, false, st) {
        st.slid += 1;
        st.moved += 1;
        if drop {
          st.slide_drop += 1;
        } else {
          st.slide_pull += 1;
        }
        return;
      }
    }
    self.meta.insert(p, meta);
    st.slept += 1;
  }

  fn slide_dir(&self, grid: &VolumeGrid, p: IVec3, level: u8) -> Option<usize> {
    let start = (((p.x as u32) ^ (p.z as u32).wrapping_mul(3)) & 3) as usize;
    let mut flat = None;
    for k in 0..4 {
      let dir = (start + k) & 3;
      let q = p + HORIZ[dir];
      if self.kind(grid, q) != Kind::Air {
        continue;
      }
      if self.kind(grid, q + IVec3::NEG_Y) == Kind::Air {
        return Some(dir);
      }
      if level > 0 && flat.is_none() {
        flat = Some(dir);
      }
    }
    flat
  }

  fn is_water(&self, grid: &VolumeGrid, p: IVec3) -> bool {
    matches!(self.kind(grid, p), Kind::Finite | Kind::Source)
  }

  fn isolated(&self, grid: &VolumeGrid, p: IVec3) -> bool {
    HORIZ.iter().all(|d| !self.is_water(grid, p + *d))
      && !self.is_water(grid, p + IVec3::Y)
      && !self.is_water(grid, p + IVec3::NEG_Y)
  }

  fn apply_move(
    &mut self,
    grid: &mut VolumeGrid,
    from: IVec3,
    to: IVec3,
    fell: bool,
    st: &mut WaterStepStats,
  ) -> bool {
    if self.kind(grid, from) != Kind::Finite {
      st.stale_moves += 1;
      return false;
    }
    let Some(materials) = self.materials else {
      return false;
    };
    let changed = grid.write_cells_untracked(&[(from, PaletteId::AIR), (to, materials.finite)]);
    if changed == 0 {
      return false;
    }
    if self.kind(grid, from) == Kind::Finite {
      st.dup_from += 1;
    }
    self.wake_around(grid, from);
    self.wake_around(grid, to);
    self.wake(grid, to);
    let mut meta = self.meta.remove(&from).unwrap_or_default();
    meta.level = if fell { FLOW_RANGE } else { meta.level.saturating_sub(1) };
    meta.moved = true;
    meta.stale = 0;
    meta.stamp = self.tick;
    self.meta.insert(to, meta);
    self.mark_chunk(from);
    self.mark_chunk(to);
    true
  }

  fn mark_chunk(&mut self, p: IVec3) {
    self.water_chunks.insert(ChunkCoord(p.div_euclid(IVec3::splat(CHUNK_SIZE))));
  }

  fn erase(&mut self, grid: &mut VolumeGrid, p: IVec3) {
    grid.write_cells_untracked(&[(p, PaletteId::AIR)]);
    self.mark_chunk(p);
    self.meta.remove(&p);
    self.finite_count = self.finite_count.saturating_sub(1);
  }

  fn apply_source_rule(&mut self, grid: &mut VolumeGrid, st: &mut WaterStepStats) {
    let Some(materials) = self.materials else {
      return;
    };
    let budget = (self.params.max_rule_fills_per_step as usize).min(self.rule_queue.len());
    for _ in 0..budget {
      let Some(origin) = self.rule_queue.iter().next().copied() else {
        break;
      };
      self.rule_queue.remove(&origin);
      let c00 = origin;
      let c10 = origin + IVec3::X;
      let c01 = origin + IVec3::Z;
      let c11 = origin + IVec3::X + IVec3::Z;
      let k00 = self.kind(grid, c00);
      let k10 = self.kind(grid, c10);
      let k01 = self.kind(grid, c01);
      let k11 = self.kind(grid, c11);
      let pair = if k00 == Kind::Source && k11 == Kind::Source {
        [(c10, k10), (c01, k01)]
      } else if k10 == Kind::Source && k01 == Kind::Source {
        [(c00, k00), (c11, k11)]
      } else {
        continue;
      };
      for (c, kind) in pair {
        if kind != Kind::Air && kind != Kind::Finite {
          continue;
        }
        if grid.write_cells_untracked(&[(c, materials.source)]) == 0 {
          continue;
        }
        if kind == Kind::Finite {
          self.finite_count = self.finite_count.saturating_sub(1);
          st.absorbed += 1;
        }
        self.meta.remove(&c);
        self.register_source(c);
        self.mark_chunk(c);
        self.wake_around(grid, c);
        for d in RULE_ORIGINS {
          self.enqueue_rule(c + d);
        }
        st.filled += 1;
      }
    }
  }

  fn enqueue_rule(&mut self, origin: IVec3) {
    if self.rule_queue.len() < 8192 {
      self.rule_queue.insert(origin);
    }
  }

  fn enqueue_diag(&mut self, grid: &VolumeGrid, p: IVec3) {
    if self.kind(grid, p + IVec3::X + IVec3::Z) == Kind::Source {
      self.enqueue_rule(p);
    }
    if self.kind(grid, p - IVec3::X - IVec3::Z) == Kind::Source {
      self.enqueue_rule(p - IVec3::X - IVec3::Z);
    }
    if self.kind(grid, p + IVec3::X - IVec3::Z) == Kind::Source {
      self.enqueue_rule(p - IVec3::Z);
    }
    if self.kind(grid, p - IVec3::X + IVec3::Z) == Kind::Source {
      self.enqueue_rule(p - IVec3::X);
    }
  }

  fn step_sources(&mut self, grid: &mut VolumeGrid, st: &mut WaterStepStats) {
    let Some(materials) = self.materials else {
      return;
    };
    let total = self.source_order.len();
    if total == 0 {
      return;
    }
    let budget = (self.params.max_sources_per_step as usize).min(total);
    let start = self.source_cursor % total;
    let cap = self.params.max_generated_per_step;
    let mut generated = 0u32;
    for k in 0..budget {
      let p = self.source_order[(start + k) % total];
      if self.kind(grid, p) != Kind::Source {
        self.sources.remove(&p);
        continue;
      }
      for d in SOURCE_DIRS {
        if generated >= cap {
          break;
        }
        let q = p + d;
        if self.kind(grid, q) == Kind::Air
          && grid.write_cells_untracked(&[(q, materials.finite)]) > 0
        {
          generated += 1;
          self.finite_count += 1;
          self
            .meta
            .insert(q, CellMeta { level: FLOW_RANGE, moved: true, stale: 0, stamp: self.tick });
          self.wake(grid, q);
          self.wake_around(grid, q);
          self.mark_chunk(q);
        }
      }
    }
    self.source_cursor = (start + budget) % total;
    if self.source_order.len() > self.sources.len() * 2 + 1024 {
      self.source_order.clear();
      self.source_order.extend(self.sources.iter().copied());
      self.source_cursor = 0;
    }
    st.generated += generated;
  }

  fn register_source(&mut self, p: IVec3) {
    if self.sources.insert(p) {
      self.source_order.push(p);
      for d in RULE_ORIGINS {
        self.enqueue_rule(p + d);
      }
    }
  }

  fn kind(&self, grid: &VolumeGrid, p: IVec3) -> Kind {
    let Some(id) = grid.get_voxel(VoxelCoord::from_ivec3(p)) else {
      let cc = ChunkCoord(p.div_euclid(IVec3::splat(CHUNK_SIZE)));
      return if grid.is_chunk_loaded(cc) { Kind::Air } else { Kind::Void };
    };
    self.classify(grid, id)
  }

  fn classify(&self, grid: &VolumeGrid, id: PaletteId) -> Kind {
    if id.is_air() {
      return Kind::Air;
    }
    if let Some(materials) = self.materials {
      if id == materials.finite {
        return Kind::Finite;
      }
      if id == materials.source {
        return Kind::Source;
      }
    }
    let flags = grid.palette().get(id).flags;
    if flags.contains(PaletteFlags::FLUID_SOURCE) || flags.contains(PaletteFlags::FLUID) {
      Kind::Source
    } else {
      Kind::Solid
    }
  }

  fn wake(&mut self, grid: &VolumeGrid, p: IVec3) {
    if self.kind(grid, p) == Kind::Finite {
      self.wake_finite(p);
    }
  }

  fn wake_finite(&mut self, p: IVec3) {
    let brick = brick_of(p);
    let state = self.bricks.entry(brick).or_insert_with(BrickActive::new);
    state.set_next(bit_of(p));
  }

  fn wake_around(&mut self, grid: &VolumeGrid, p: IVec3) {
    for d in NEIGHBORS {
      self.wake(grid, p + d);
    }
  }

  fn note_void(&mut self, p: IVec3, void: IVec3) {
    let cc = ChunkCoord(void.div_euclid(IVec3::splat(CHUNK_SIZE)));
    self.waiting.entry(cc).or_default().insert(p);
  }

  fn scan_chunk(&mut self, grid: &VolumeGrid, cc: ChunkCoord) -> u32 {
    let mut bricks = std::mem::take(&mut self.scan_bricks);
    bricks.clear();
    let visited = grid.for_each_brick(cc, |origin, state| bricks.push((origin, state)));
    for (origin, state) in bricks.drain(..) {
      self.register_brick(grid, origin, state);
    }
    self.scan_bricks = bricks;
    visited as u32
  }

  fn register_brick(&mut self, grid: &VolumeGrid, origin: IVec3, state: BrickState) {
    if state == BrickState::Air {
      return;
    }
    match state {
      BrickState::Solid(id) => match self.classify(grid, id) {
        Kind::Source => {
          if !self.scan_sources {
            return;
          }
          for y in 0..BRICK {
            for z in 0..BRICK {
              for x in 0..BRICK {
                let p = origin + IVec3::new(x, y, z);
                if self.exposed_non_top(grid, p) {
                  self.register_source(p);
                }
              }
            }
          }
        }
        Kind::Finite => {
          for y in 0..BRICK {
            for z in 0..BRICK {
              for x in 0..BRICK {
                let p = origin + IVec3::new(x, y, z);
                if self.exposed_any(grid, p) {
                  self.wake_finite(p);
                }
              }
            }
          }
        }
        _ => {}
      },
      BrickState::Mixed => {
        for y in 0..BRICK {
          for z in 0..BRICK {
            for x in 0..BRICK {
              let p = origin + IVec3::new(x, y, z);
              let Some(id) = grid.get_voxel(VoxelCoord::from_ivec3(p)) else {
                continue;
              };
              match self.classify(grid, id) {
                Kind::Source if self.scan_sources && self.exposed_non_top(grid, p) => {
                  self.register_source(p);
                }
                Kind::Finite if self.exposed_any(grid, p) => self.wake_finite(p),
                _ => {}
              }
            }
          }
        }
      }
      BrickState::Air => {}
    }
  }

  fn exposed_any(&self, grid: &VolumeGrid, p: IVec3) -> bool {
    NEIGHBORS.iter().any(|d| self.kind(grid, p + *d) == Kind::Air)
  }

  fn exposed_non_top(&self, grid: &VolumeGrid, p: IVec3) -> bool {
    SOURCE_DIRS.iter().any(|d| self.kind(grid, p + *d) == Kind::Air)
  }

  fn wake_edits(&mut self, grid: &VolumeGrid, lo: IVec3, hi: IVec3) {
    let a = lo - IVec3::ONE;
    let b = hi + IVec3::ONE;
    let mut seen = 0u32;
    for y in a.y..b.y {
      for z in a.z..b.z {
        for x in a.x..b.x {
          if seen >= self.params.max_edit_cells {
            return;
          }
          seen += 1;
          let p = IVec3::new(x, y, z);
          match self.kind(grid, p) {
            Kind::Finite => {
              self.wake_finite(p);
              self.enqueue_diag(grid, p);
            }
            Kind::Source => {
              self.register_source(p);
              for d in RULE_ORIGINS {
                self.enqueue_rule(p + d);
              }
            }
            Kind::Air => self.enqueue_diag(grid, p),
            _ => {}
          }
        }
      }
    }
  }

  fn drop_chunk(&mut self, cc: ChunkCoord) {
    let base = cc.0 * CHUNK_SIZE;
    let limit = base + IVec3::splat(CHUNK_SIZE);
    let inside = |p: IVec3| p.cmpge(base).all() && p.cmplt(limit).all();
    self.bricks.retain(|brick, _| ChunkCoord(brick.div_euclid(IVec3::splat(BRICK))) != cc);
    self.sources.retain(|p| !inside(*p));
    self.next_sources.retain(|p| !inside(*p));
    self.meta.retain(|p, _| !inside(*p));
    self.rule_queue.retain(|p| !inside(*p));
    self.waiting.remove(&cc);
  }
}

fn brick_of(p: IVec3) -> IVec3 {
  p.div_euclid(IVec3::splat(BRICK))
}

fn bit_of(p: IVec3) -> u16 {
  let local = p & IVec3::splat(BRICK_MASK);
  ((local.y << 8) | (local.z << BRICK_SHIFT) | local.x) as u16
}

fn decode(bit: u16) -> IVec3 {
  let x = (bit & 15) as i32;
  let z = ((bit >> 4) & 15) as i32;
  let y = (bit >> 8) as i32;
  IVec3::new(x, y, z)
}
