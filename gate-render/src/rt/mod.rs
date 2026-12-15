use bevy::{
  prelude::*,
  render::{
    Render, RenderApp, RenderSystems,
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    renderer::{RenderDevice, RenderQueue},
  },
};
use gate_voxel::{BrickState, CHUNK_SIZE, ChunkCoord, LEVEL_EXTENT, VolumeGrid};
use std::{
  collections::{HashMap, VecDeque},
  sync::{Arc, Mutex, OnceLock},
  time::{Duration, Instant},
};
use wgpu::util::DeviceExt;

pub const BRICK: i32 = LEVEL_EXTENT[2];
pub const AABB_STRIDE: u64 = 24;

type ChunkWant = (ChunkCoord, bool, bool, u8);
type MergedAabb = HashMap<(i32, i32, i32), ([f32; 3], [f32; 3])>;

const FEED_CHUNKS_PER_FRAME: usize = 32;
const BLAS_BUILDS_PER_FRAME: usize = 32;
const LOG_INTERVAL: Duration = Duration::from_secs(1);
const RT_RADIUS: f32 = 65536.0;
const TLAS_REBUILD: Duration = Duration::from_millis(250);

fn level_for(origin: [f32; 3], cam: Vec3) -> u8 {
  let center = Vec3::from_array(origin) + Vec3::splat(CHUNK_SIZE as f32 * 0.5);
  let d = center.distance(cam);
  if d < 2048.0 {
    0
  } else if d < 4096.0 {
    1
  } else if d < 8192.0 {
    2
  } else {
    3
  }
}

fn chunk_in_range(origin: [f32; 3], cam: Vec3) -> bool {
  let center = Vec3::from_array(origin) + Vec3::splat(CHUNK_SIZE as f32 * 0.5);
  center.distance(cam) <= RT_RADIUS + CHUNK_SIZE as f32 * 1.74
}

#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct BrickAabb {
  pub min: [f32; 3],
  pub max: [f32; 3],
}

#[derive(Resource, Clone, Copy, Default, ExtractResource)]
#[extract_app(bevy::render::RenderApp)]
pub struct RtFocus(pub Vec3);

#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct ChunkMeta {
  pub origin: [f32; 3],
  pub bricks: u32,
  pub base: u32,
  pub pad: [u32; 3],
}

#[derive(Clone, Debug)]
pub struct ChunkAabbs {
  pub coord: ChunkCoord,
  pub origin: [f32; 3],
  pub level: u8,
  pub aabbs: Vec<BrickAabb>,
}

pub enum RtDelta {
  Reset,
  Remove(ChunkCoord),
  Upsert(ChunkAabbs),
  Ensure(ChunkAabbs),
}

#[derive(Resource, Clone, Default, ExtractResource)]
#[extract_app(bevy::render::RenderApp)]
pub struct RtAabbFeed {
  pub deltas: Arc<Mutex<VecDeque<RtDelta>>>,
}

#[derive(Resource)]
struct RtFeedBuilder {
  epoch: u64,
  cursor: usize,
  edit_seq: u64,
  init: bool,
  queue: VecDeque<(ChunkCoord, bool, bool, u8)>,
  queued: std::collections::HashSet<ChunkCoord>,
  levels: HashMap<ChunkCoord, u8>,
  focus: Vec3,
}

impl Default for RtFeedBuilder {
  fn default() -> Self {
    Self {
      epoch: u64::MAX,
      cursor: 0,
      edit_seq: 0,
      init: false,
      queue: VecDeque::new(),
      queued: std::collections::HashSet::new(),
      levels: HashMap::new(),
      focus: Vec3::ZERO,
    }
  }
}

pub struct ChunkRt {
  pub coord: ChunkCoord,
  pub origin: [f32; 3],
  pub level: u8,
  pub blas: wgpu::Blas,
  pub aabb: wgpu::Buffer,
  pub bricks: u32,
}

#[derive(Resource, Default)]
pub struct RtWorld {
  chunks: Vec<ChunkRt>,
  index: HashMap<ChunkCoord, usize>,
  tlas: Option<wgpu::Tlas>,
  capacity: u32,
  metas: Option<wgpu::Buffer>,
  pending: VecDeque<RtDelta>,
  pub bricks: u32,
  pub generation: u64,
  last_log: Option<Instant>,
  last_rebuild: Option<Instant>,
  tlas_dirty: bool,
}

pub struct RtPlugin;

impl Plugin for RtPlugin {
  fn build(&self, app: &mut App) {
    app
      .init_resource::<RtAabbFeed>()
      .init_resource::<RtFeedBuilder>()
      .init_resource::<RtFocus>()
      .add_plugins((
        ExtractResourcePlugin::<RtAabbFeed>::default(),
        ExtractResourcePlugin::<RtFocus>::default(),
      ))
      .add_systems(Update, feed_aabbs);
    let Some(render_app) = app.get_sub_app_mut(RenderApp) else { return };
    render_app
      .init_resource::<RtWorld>()
      .add_systems(Render, sync_rt.in_set(RenderSystems::PrepareResources));
  }
}

pub(crate) fn rt_enabled() -> bool {
  static ON: OnceLock<bool> = OnceLock::new();
  *ON.get_or_init(|| std::env::var_os("GATE_RT").is_some())
}

pub(crate) fn rt_shadow_enabled() -> bool {
  static ON: OnceLock<bool> = OnceLock::new();
  *ON.get_or_init(|| std::env::var_os("GATE_RT_SHADOW").is_some())
}

fn feed_aabbs(
  scene: Option<Res<crate::brickmap::VoxelScene>>,
  focus: Res<RtFocus>,
  feed: Res<RtAabbFeed>,
  mut builder: ResMut<RtFeedBuilder>,
) {
  if !rt_enabled() {
    return;
  }
  let Some(scene) = scene else { return };
  let grid = scene.volumes.main();
  let cam_pos = focus.0;

  let epoch = grid.resident_log_epoch();
  let mut deltas = feed.deltas.lock().unwrap_or_else(|e| e.into_inner());
  let vpm = grid.voxel_per_meter();
  let focus_v = cam_pos * vpm;
  let cull = cam_pos.length_squared() > 0.0;
  let mut want: Vec<ChunkWant> = Vec::new();
  if !builder.init || epoch != builder.epoch {
    builder.init = true;
    builder.epoch = epoch;
    builder.cursor = grid.resident_log_len();
    builder.queue.clear();
    builder.queued.clear();
    builder.levels.clear();
    builder.focus = focus.0;
    for coord in grid.chunk_coords() {
      let org = coord.0 * CHUNK_SIZE;
      let origin = [org.x as f32, org.y as f32, org.z as f32];
      if cull && !chunk_in_range(origin, focus_v) {
        continue;
      }
      let level = level_for(origin, focus_v);
      builder.levels.insert(coord, level);
      want.push((coord, true, false, level));
    }
    deltas.push_back(RtDelta::Reset);
  } else {
    for change in grid.resident_log_from(builder.cursor) {
      let org = change.c.0 * CHUNK_SIZE;
      let level = level_for([org.x as f32, org.y as f32, org.z as f32], focus_v);
      builder.levels.insert(change.c, level);
      want.push((change.c, change.mounted, true, level));
    }
    builder.cursor = grid.resident_log_len();
  }
  let edit_seq = grid.edit_log_seq();
  if edit_seq != builder.edit_seq {
    for (lo, _hi) in grid.edits_since(builder.edit_seq) {
      let coord = ChunkCoord(lo.div_euclid(IVec3::splat(CHUNK_SIZE)));
      let org = coord.0 * CHUNK_SIZE;
      let level = level_for([org.x as f32, org.y as f32, org.z as f32], focus_v);
      builder.levels.insert(coord, level);
      want.push((coord, true, true, level));
    }
    builder.edit_seq = edit_seq;
  }
  if cam_pos.distance_squared(builder.focus) > 128.0 * 128.0 {
    builder.focus = cam_pos;
    if cull {
      for coord in grid.chunk_coords() {
        let org = coord.0 * CHUNK_SIZE;
        let origin = [org.x as f32, org.y as f32, org.z as f32];
        if !chunk_in_range(origin, focus_v) {
          continue;
        }
        let level = level_for(origin, focus_v);
        if builder.levels.get(&coord).copied() != Some(level) {
          builder.levels.insert(coord, level);
          want.push((coord, true, true, level));
        }
      }
    }
  }
  for (coord, upsert, force, level) in want {
    if builder.queued.insert(coord) {
      builder.queue.push_back((coord, upsert, force, level));
    }
  }
  let t0 = Instant::now();
  for _ in 0..FEED_CHUNKS_PER_FRAME {
    if t0.elapsed() > std::time::Duration::from_micros(1500) {
      break;
    }
    let Some((coord, upsert, force, level)) = builder.queue.pop_front() else { break };
    builder.queued.remove(&coord);
    if !upsert {
      deltas.push_back(RtDelta::Remove(coord));
      continue;
    }
    if let Some(chunk) = chunk_aabbs(grid, coord, level) {
      if cull && !chunk_in_range(chunk.origin, focus_v) {
        deltas.push_back(RtDelta::Remove(coord));
      } else if force {
        deltas.push_back(RtDelta::Upsert(chunk));
      } else {
        deltas.push_back(RtDelta::Ensure(chunk));
      }
    } else {
      deltas.push_back(RtDelta::Remove(coord));
    }
  }
}

fn sync_rt(
  device: Res<RenderDevice>,
  queue: Res<RenderQueue>,
  feed: Option<Res<RtAabbFeed>>,
  focus: Res<RtFocus>,
  scene: Option<Res<crate::brickmap::VoxelScene>>,
  mut world: ResMut<RtWorld>,
) {
  if !rt_enabled() {
    return;
  }
  let Some(feed) = feed else { return };
  let mut deltas = feed.deltas.lock().unwrap_or_else(|e| e.into_inner());
  while let Some(delta) = deltas.pop_front() {
    world.pending.push_back(delta);
  }
  drop(deltas);
  let pending = world.pending.len();
  if pending > 0 && world.generation.is_multiple_of(120) {
    debug!(target: "gate", "RT 队列 → {}", pending);
  }
  let vpm = scene.as_ref().map_or(1.0, |s| s.volumes.main().voxel_per_meter());
  world.flush(device.wgpu_device(), &queue, focus.0, vpm);
}

fn chunk_aabbs(grid: &VolumeGrid, coord: ChunkCoord, level: u8) -> Option<ChunkAabbs> {
  let origin = coord.0 * CHUNK_SIZE;
  let mut aabbs = Vec::new();
  grid.for_each_brick(coord, |brick, state| match state {
    BrickState::Air => {}
    BrickState::Solid(_) => {
      let local = (brick - origin).as_vec3();
      aabbs.push(BrickAabb {
        min: local.to_array(),
        max: (local + Vec3::splat(BRICK as f32)).to_array(),
      });
    }
    BrickState::Mixed => {
      let (mn, mx) =
        grid.brick_solid_bounds(brick).unwrap_or((brick, brick + IVec3::splat(BRICK - 1)));
      aabbs.push(BrickAabb {
        min: (mn - origin).as_vec3().to_array(),
        max: ((mx + IVec3::ONE) - origin).as_vec3().to_array(),
      });
    }
  });
  if level > 0 {
    let step = (BRICK as f32) * (1 << level) as f32;
    let mut merged: MergedAabb = HashMap::new();
    for a in &aabbs {
      let key = (
        (a.min[0] / step).floor() as i32,
        (a.min[1] / step).floor() as i32,
        (a.min[2] / step).floor() as i32,
      );
      merged
        .entry(key)
        .and_modify(|(lo, hi)| {
          for i in 0..3 {
            lo[i] = lo[i].min(a.min[i]);
            hi[i] = hi[i].max(a.max[i]);
          }
        })
        .or_insert((a.min, a.max));
    }
    aabbs = merged.into_values().map(|(min, max)| BrickAabb { min, max }).collect();
  }
  (!aabbs.is_empty()).then_some(ChunkAabbs {
    coord,
    origin: origin.as_vec3().to_array(),
    level,
    aabbs,
  })
}

impl RtWorld {
  fn flush(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, focus: Vec3, vpm: f32) {
    let mut dirty = false;
    let focus = focus * vpm;
    if focus.length_squared() > 0.0 {
      let before = self.chunks.len();
      self.chunks.retain(|c| chunk_in_range(c.origin, focus));
      if self.chunks.len() != before {
        self.index.clear();
        for (i, c) in self.chunks.iter().enumerate() {
          self.index.insert(c.coord, i);
        }
        dirty = true;
      }
    }
    let mut built: Vec<usize> = Vec::new();
    while let Some(delta) = self.pending.front() {
      match delta {
        RtDelta::Reset => {
          self.pending.pop_front();
          self.chunks.clear();
          self.index.clear();
          self.tlas = None;
          self.metas = None;
          self.capacity = 0;
          self.tlas_dirty = true;
          built.clear();
          dirty = true;
        }
        RtDelta::Remove(coord) => {
          let coord = *coord;
          self.pending.pop_front();
          if let Some(i) = self.index.remove(&coord) {
            let last = self.chunks.len() - 1;
            self.chunks.swap_remove(i);
            if i != last {
              self.index.insert(self.chunks[i].coord, i);
            }
            dirty = true;
          }
        }
        RtDelta::Ensure(_) => {
          if built.len() >= BLAS_BUILDS_PER_FRAME {
            break;
          }
          let Some(RtDelta::Ensure(chunk)) = self.pending.pop_front() else { break };
          if self.index.contains_key(&chunk.coord) {
            continue;
          }
          let (blas, aabb) = build_blas(device, &chunk);
          let idx = self.chunks.len();
          self.index.insert(chunk.coord, idx);
          self.chunks.push(ChunkRt {
            coord: chunk.coord,
            origin: chunk.origin,
            level: chunk.level,
            blas,
            aabb,
            bricks: chunk.aabbs.len() as u32,
          });
          built.push(idx);
          dirty = true;
        }
        RtDelta::Upsert(_) => {
          if built.len() >= BLAS_BUILDS_PER_FRAME {
            break;
          }
          let Some(RtDelta::Upsert(chunk)) = self.pending.pop_front() else { break };
          let (blas, aabb) = build_blas(device, &chunk);
          let bricks = chunk.aabbs.len() as u32;
          if let Some(&i) = self.index.get(&chunk.coord) {
            self.chunks[i].level = chunk.level;
            self.chunks[i].blas = blas;
            self.chunks[i].aabb = aabb;
            self.chunks[i].bricks = bricks;
            built.push(i);
          } else {
            let idx = self.chunks.len();
            self.index.insert(chunk.coord, idx);
            self.chunks.push(ChunkRt {
              coord: chunk.coord,
              origin: chunk.origin,
              level: chunk.level,
              blas,
              aabb,
              bricks,
            });
            built.push(idx);
          }
          dirty = true;
        }
      }
    }
    if dirty {
      self.tlas_dirty = true;
    }

    let sizes: Vec<wgpu::BlasAABBGeometrySizeDescriptor> = built
      .iter()
      .map(|&i| wgpu::BlasAABBGeometrySizeDescriptor {
        primitive_count: self.chunks[i].bricks,
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
      })
      .collect();
    let entries: Vec<wgpu::BlasBuildEntry> = built
      .iter()
      .enumerate()
      .map(|(k, &i)| wgpu::BlasBuildEntry {
        blas: &self.chunks[i].blas,
        geometry: wgpu::BlasGeometries::AabbGeometries(vec![wgpu::BlasAabbGeometry {
          size: &sizes[k],
          stride: AABB_STRIDE,
          aabb_buffer: &self.chunks[i].aabb,
          primitive_offset: 0,
        }]),
      })
      .collect();
    if !entries.is_empty() {
      let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt blas") });
      encoder.build_acceleration_structures(entries.iter(), None::<&wgpu::Tlas>);
      queue.submit(Some(encoder.finish()));
      self.tlas_dirty = true;
      return;
    }

    if !self.tlas_dirty {
      return;
    }
    if self.tlas.is_some() && self.last_rebuild.is_some_and(|t| t.elapsed() < TLAS_REBUILD) {
      return;
    }
    self.tlas_dirty = false;
    self.last_rebuild = Some(Instant::now());

    let t0 = Instant::now();
    if self.chunks.is_empty() {
      self.tlas = None;
      self.metas = None;
      self.bricks = 0;
      return;
    }
    if self.capacity < self.chunks.len() as u32 {
      self.capacity = (self.chunks.len() as u32).next_power_of_two().max(64);
      self.tlas = Some(device.create_tlas(&wgpu::CreateTlasDescriptor {
        label: Some("rt tlas"),
        max_instances: self.capacity,
        flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
        update_mode: wgpu::AccelerationStructureUpdateMode::Build,
      }));
    }
    {
      let Some(tlas) = self.tlas.as_mut() else { return };
      let instances = tlas.get_mut_slice(0..self.chunks.len()).expect("tlas instance range");
      for (i, chunk) in self.chunks.iter().enumerate() {
        let o = Vec3::from_array(chunk.origin);
        instances[i] = Some(wgpu::TlasInstance::new(
          &chunk.blas,
          [1.0, 0.0, 0.0, o.x, 0.0, 1.0, 0.0, o.y, 0.0, 0.0, 1.0, o.z],
          i as u32,
          0xFF,
        ));
      }
    }
    let Some(tlas) = self.tlas.as_ref() else { return };

    let metas: Vec<ChunkMeta> = self
      .chunks
      .iter()
      .map(|c| ChunkMeta {
        origin: c.origin,
        bricks: c.bricks,
        base: 0,
        pad: [c.level as u32, 0, 0],
      })
      .collect();
    self.metas = Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
      label: Some("rt chunk metas"),
      contents: bytemuck::cast_slice(&metas),
      usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
    }));
    self.bricks = self.chunks.iter().map(|c| c.bricks).sum();

    let mut encoder =
      device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("rt tlas") });
    encoder.build_acceleration_structures(std::iter::empty::<&wgpu::BlasBuildEntry>(), Some(tlas));
    queue.submit(Some(encoder.finish()));
    self.generation += 1;
    if self.last_log.is_none_or(|t| t.elapsed() >= LOG_INTERVAL) {
      self.last_log = Some(Instant::now());
      info!(
        target: "gate",
        "RT 世界 → chunks={} bricks={} fresh={} gen={} {:.1}ms",
        self.chunks.len(),
        self.bricks,
        built.len(),
        self.generation,
        t0.elapsed().as_secs_f32() * 1000.0,
      );
    }
  }

  pub fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("rt world"),
      entries: &[
        wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::AccelerationStructure { vertex_return: false },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 1,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
      ],
    })
  }

  pub fn bind(
    &self,
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
  ) -> Option<wgpu::BindGroup> {
    let tlas = self.tlas.as_ref()?;
    let metas = self.metas.as_ref()?;
    Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
      label: Some("rt world"),
      layout,
      entries: &[
        wgpu::BindGroupEntry {
          binding: 0,
          resource: wgpu::BindingResource::AccelerationStructure(tlas),
        },
        wgpu::BindGroupEntry { binding: 1, resource: metas.as_entire_binding() },
      ],
    }))
  }

  pub fn tlas(&self) -> Option<&wgpu::Tlas> {
    self.tlas.as_ref()
  }

  pub fn chunk_count(&self) -> usize {
    self.chunks.len()
  }
}

fn build_blas(device: &wgpu::Device, chunk: &ChunkAabbs) -> (wgpu::Blas, wgpu::Buffer) {
  let aabb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
    label: Some("rt brick aabbs"),
    contents: bytemuck::cast_slice(&chunk.aabbs),
    usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
  });
  let size = wgpu::BlasAABBGeometrySizeDescriptor {
    primitive_count: chunk.aabbs.len() as u32,
    flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
  };
  let blas = device.create_blas(
    &wgpu::CreateBlasDescriptor {
      label: Some("rt chunk blas"),
      flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
      update_mode: wgpu::AccelerationStructureUpdateMode::Build,
    },
    wgpu::BlasGeometrySizeDescriptors::AABBs { descriptors: vec![size] },
  );
  (blas, aabb)
}
