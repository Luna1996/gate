use bevy::ecs::resource::Resource;
use bevy::render::renderer::RenderDevice;
use bytemuck::{Pod, Zeroable};
use std::collections::{HashMap, HashSet};

pub const DECO_SHADER: &str = include_str!("../../assets/shaders/deco.wgsl");
const DECO_TILE_INSTANCES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DecoInstance {
  pub pos: [f32; 4],
  pub data: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DecoTile {
  pub grid: u32,
  pub cx: i32,
  pub cy: i32,
  pub cz: i32,
  pub start: u32,
  pub count: u32,
  pub max_size: f32,
  pub pad1: u32,
  pub bmin: [f32; 4],
  pub bmax: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct DecoUniform {
  pub view_proj: [[f32; 4]; 4],
  pub inv_view_proj: [[f32; 4]; 4],
  pub cam_time: [f32; 4],
  pub screen: [f32; 4],
  pub sun: [f32; 4],
  pub sun_col: [f32; 4],
  pub sky_col: [f32; 4],
  pub lod: [f32; 4],
  pub planes: [[f32; 4]; 6],
  pub jitter: [f32; 4],
}

pub fn cull_planes(view_proj: &[[f32; 4]; 4]) -> [[f32; 4]; 6] {
  let row = |i: usize| [view_proj[0][i], view_proj[1][i], view_proj[2][i], view_proj[3][i]];
  let r0 = row(0);
  let r1 = row(1);
  let r2 = row(2);
  let r3 = row(3);
  let add = |a: [f32; 4], b: [f32; 4], s: f32| {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2], a[3] + s * b[3]]
  };
  let mut planes = [
    add(r3, r0, 1.0),
    add(r3, r0, -1.0),
    add(r3, r1, 1.0),
    add(r3, r1, -1.0),
    add(r3, r2, 1.0),
    add(r3, r2, -1.0),
  ];
  for p in &mut planes {
    let inv = 1.0 / (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt().max(1e-6);
    for c in p.iter_mut() {
      *c *= inv;
    }
  }
  planes
}

#[derive(Resource, Default)]
pub struct DecoSnapshot {
  pub updates: Vec<DecoUpdate>,
  pub full: Option<Vec<DecoInstance>>,
  pub tiles: Vec<DecoTile>,
  pub count: u32,
  pub capacity: u32,
  pub rev: u64,
}

pub struct DecoUpdate {
  pub offset: u32,
  pub instances: Vec<DecoInstance>,
}

#[derive(Resource, Default)]
pub struct DecoGpu {
  pub pipeline: Option<wgpu::RenderPipeline>,
  pub cull_pipeline: Option<wgpu::ComputePipeline>,
  pub layout: Option<wgpu::BindGroupLayout>,
  pub cull_layout: Option<wgpu::BindGroupLayout>,
  pub instance_buf: Option<wgpu::Buffer>,
  pub tile_buf: Option<wgpu::Buffer>,
  pub visible_buf: Option<wgpu::Buffer>,
  pub shade_buf: Option<wgpu::Buffer>,
  pub args_buf: Option<wgpu::Buffer>,
  pub uniform_buf: Option<wgpu::Buffer>,
  pub bind_group: Option<wgpu::BindGroup>,
  pub cull_bind_group: Option<wgpu::BindGroup>,
  pub color_tex: Option<wgpu::Texture>,
  pub color_view: Option<wgpu::TextureView>,
  pub depth_tex: Option<wgpu::Texture>,
  pub depth_view: Option<wgpu::TextureView>,
  pub tex_size: (u32, u32),
  pub count: u32,
  pub tile_count: u32,
  pub rev: u64,
  pub format: Option<wgpu::TextureFormat>,
}

fn pack_rgb(c: [u8; 3]) -> u32 {
  c[0] as u32 | ((c[1] as u32) << 8) | ((c[2] as u32) << 16)
}

fn pack_q8(v: f32) -> u32 {
  ((v.clamp(-1.0, 1.0) * 127.0).round() as i32 as u8) as u32
}

fn make_instance(vi: usize, base: [f32; 3], d: &gate_voxel::Decoration) -> DecoInstance {
  let dir = d.dir;
  let w0 = pack_q8(dir[0])
    | (pack_q8(dir[1]) << 8)
    | (pack_q8(dir[2]) << 16)
    | (pack_q8(d.normal[0]) << 24);
  let seg = ((d.len * 256.0).round() as i32).clamp(0, 65535) as u32;
  let w1 = pack_q8(d.normal[1]) | (pack_q8(d.normal[2]) << 8) | (seg << 16);
  let tag = d.face as u32;
  let w2 = (pack_rgb(d.color) & 0xFFFFFF) | (tag << 24);
  let w3 = vi as u32;
  DecoInstance {
    pos: [base[0] + d.pos[0], base[1] + d.pos[1], base[2] + d.pos[2], d.size],
    data: [w0, w1, w2, w3],
  }
}

pub fn next_rev() -> u64 {
  static REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
  REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

pub fn enabled() -> bool {
  static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
  *ON.get_or_init(|| std::env::var("GATE_DECO").map_or(true, |v| v != "0"))
}

pub fn collect(volumes: &gate_voxel::Volumes) -> Vec<DecoInstance> {
  let mut out = Vec::new();
  for (vi, grid) in volumes.list.iter().enumerate() {
    if grid.is_far_level() {
      continue;
    }
    for cc in grid.chunk_coords() {
      let Some(tree) = grid.chunk(cc) else { continue };
      let base = [
        (cc.0.x as f32) * gate_voxel::CHUNK_SIZE as f32,
        (cc.0.y as f32) * gate_voxel::CHUNK_SIZE as f32,
        (cc.0.z as f32) * gate_voxel::CHUNK_SIZE as f32,
      ];
      out.extend(tree.decorations().iter().map(|d| make_instance(vi, base, d)));
    }
  }
  out
}

type ChunkKey = (usize, i32, i32, i32);
struct CachedChunk {
  start: u32,
  instances: Vec<DecoInstance>,
}

#[derive(Default)]
pub struct DecoCache {
  keys: Vec<(usize, i32, i32, i32, u64)>,
  order: Vec<ChunkKey>,
  chunks: HashMap<ChunkKey, CachedChunk>,
  count: u32,
  capacity: u32,
}

fn build_instances(
  vi: usize,
  cc: gate_voxel::ChunkCoord,
  d: &[gate_voxel::Decoration],
) -> Vec<DecoInstance> {
  let base = [
    (cc.0.x as f32) * gate_voxel::CHUNK_SIZE as f32,
    (cc.0.y as f32) * gate_voxel::CHUNK_SIZE as f32,
    (cc.0.z as f32) * gate_voxel::CHUNK_SIZE as f32,
  ];
  let mut v = Vec::with_capacity(d.len());
  for d in d {
    v.push(make_instance(vi, base, d));
  }
  v
}

impl DecoCache {
  fn remove_chunk(&mut self, key: ChunkKey, updates: &mut Vec<DecoUpdate>) {
    let Some(slot) = self.chunks.remove(&key) else { return };
    let Some(pos) = self.order.iter().position(|k| *k == key) else { return };
    let Some(last) = self.order.pop() else { return };
    self.count -= slot.instances.len() as u32;
    if last != key {
      if let Some(moved) = self.chunks.get_mut(&last) {
        moved.start = slot.start;
        updates.push(DecoUpdate { offset: slot.start, instances: moved.instances.clone() });
      }
      self.order[pos] = last;
    }
  }

  fn put_chunk(
    &mut self,
    key: ChunkKey,
    instances: Vec<DecoInstance>,
    updates: &mut Vec<DecoUpdate>,
  ) {
    if self.chunks.contains_key(&key) {
      self.remove_chunk(key, updates);
    }
    let start = self.count;
    self.count += instances.len() as u32;
    updates.push(DecoUpdate { offset: start, instances: instances.clone() });
    self.order.push(key);
    self.chunks.insert(key, CachedChunk { start, instances });
  }
}

pub fn refresh_cache(volumes: &gate_voxel::Volumes, cache: &mut DecoCache) -> Option<DecoSnapshot> {
  let mut keys = Vec::new();
  for (vi, grid) in volumes.list.iter().enumerate() {
    if grid.is_far_level() {
      continue;
    }
    for cc in grid.chunk_coords() {
      let Some(tree) = grid.chunk(cc) else { continue };
      let d = tree.decorations();
      if !d.is_empty() {
        keys.push((vi, cc.0.x, cc.0.y, cc.0.z, tree.deco_rev()));
      }
    }
  }
  keys.sort_unstable();
  if keys == cache.keys {
    return None;
  }
  let old_keys = std::mem::take(&mut cache.keys);
  let old_rev: HashMap<ChunkKey, u64> =
    old_keys.iter().map(|(vi, x, y, z, rev)| ((*vi, *x, *y, *z), *rev)).collect();
  let new_keys: HashSet<ChunkKey> = keys.iter().map(|(vi, x, y, z, _)| (*vi, *x, *y, *z)).collect();
  let mut updates = Vec::new();
  for (vi, x, y, z, _) in &old_keys {
    let k = (*vi, *x, *y, *z);
    if !new_keys.contains(&k) {
      cache.remove_chunk(k, &mut updates);
    }
  }
  for (vi, grid) in volumes.list.iter().enumerate() {
    if grid.is_far_level() {
      continue;
    }
    for cc in grid.chunk_coords() {
      let Some(tree) = grid.chunk(cc) else { continue };
      let d = tree.decorations();
      if d.is_empty() {
        continue;
      }
      let k = (vi, cc.0.x, cc.0.y, cc.0.z);
      let rev = tree.deco_rev();
      if old_rev.get(&k) == Some(&rev) {
        continue;
      }
      let instances = build_instances(vi, cc, d);
      cache.put_chunk(k, instances, &mut updates);
    }
  }
  cache.keys = keys;
  let mut tiles = Vec::new();
  for k in &cache.order {
    let Some(c) = cache.chunks.get(k) else { continue };
    let mut off = 0;
    while off < c.instances.len() {
      let count = (c.instances.len() - off).min(DECO_TILE_INSTANCES);
      let mut max_size = 0.0f32;
      let mut bmin = [f32::INFINITY; 3];
      let mut bmax = [f32::NEG_INFINITY; 3];
      for inst in &c.instances[off..off + count] {
        max_size = max_size.max(inst.pos[3]);
        let seg = ((inst.data[1] >> 16) & 0xFFFF) as f32 / 256.0;
        let ext = seg + inst.pos[3] * 2.0 + 1.0;
        for a in 0..3 {
          bmin[a] = bmin[a].min(inst.pos[a] - ext);
          bmax[a] = bmax[a].max(inst.pos[a] + ext);
        }
      }
      tiles.push(DecoTile {
        grid: k.0 as u32,
        cx: k.1,
        cy: k.2,
        cz: k.3,
        start: c.start + off as u32,
        count: count as u32,
        max_size,
        bmin: [bmin[0], bmin[1], bmin[2], 0.0],
        bmax: [bmax[0], bmax[1], bmax[2], 0.0],
        ..Default::default()
      });
      off += count;
    }
  }
  let mut full = None;
  if cache.count > cache.capacity {
    let cap = if cache.count >= 8_388_608 {
      cache.count.saturating_add((cache.count / 16).max(1_048_576))
    } else {
      cache.count.next_power_of_two().max(1024)
    };
    cache.capacity = cap.next_multiple_of(65_536);
    let mut all = Vec::with_capacity(cache.count as usize);
    for k in &cache.order {
      if let Some(c) = cache.chunks.get(k) {
        all.extend_from_slice(&c.instances);
      }
    }
    updates.clear();
    full = Some(all);
  }
  bevy::log::debug!(
    "DECO[refresh] → {} inst / {} chunks / {} updates / full={}",
    cache.count,
    cache.chunks.len(),
    updates.len(),
    full.is_some()
  );
  Some(DecoSnapshot {
    updates,
    full,
    tiles,
    count: cache.count,
    capacity: cache.capacity,
    rev: next_rev(),
  })
}

impl DecoGpu {
  pub fn ensure_target(&mut self, device: &RenderDevice, w: u32, h: u32) {
    if self.color_view.is_some() && self.tex_size == (w, h) {
      return;
    }
    let tex = device.wgpu_device().create_texture(&wgpu::TextureDescriptor {
      label: Some("gate_deco_color"),
      size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
      mip_level_count: 1,
      sample_count: 1,
      dimension: wgpu::TextureDimension::D2,
      format: wgpu::TextureFormat::Rgba16Float,
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
      view_formats: &[],
    });
    self.color_view = Some(tex.create_view(&wgpu::TextureViewDescriptor::default()));
    self.color_tex = Some(tex);
    let depth = device.wgpu_device().create_texture(&wgpu::TextureDescriptor {
      label: Some("gate_deco_depth"),
      size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
      mip_level_count: 1,
      sample_count: 1,
      dimension: wgpu::TextureDimension::D2,
      format: wgpu::TextureFormat::Depth32Float,
      usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
      view_formats: &[],
    });
    self.depth_view = Some(depth.create_view(&wgpu::TextureViewDescriptor::default()));
    self.depth_tex = Some(depth);
    self.tex_size = (w, h);
  }

  pub fn ensure_pipeline(&mut self, device: &RenderDevice, format: wgpu::TextureFormat) {
    if self.pipeline.is_some() && self.format == Some(format) {
      return;
    }
    let dev = device.wgpu_device();
    let layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("gate_deco_layout"),
      entries: &[
        wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 1,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 2,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 3,
          visibility: wgpu::ShaderStages::FRAGMENT,
          ty: wgpu::BindingType::Texture {
            multisampled: false,
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 5,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 8,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 9,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 10,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 11,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 12,
          visibility: wgpu::ShaderStages::VERTEX,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 13,
          visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
      ],
    });
    let cull_layout = dev.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
      label: Some("gate_deco_cull_layout"),
      entries: &[
        wgpu::BindGroupLayoutEntry {
          binding: 0,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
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
        wgpu::BindGroupLayoutEntry {
          binding: 2,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 3,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Texture {
            multisampled: false,
            sample_type: wgpu::TextureSampleType::Uint,
            view_dimension: wgpu::TextureViewDimension::D2,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 6,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 7,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 8,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 9,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 10,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 11,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 12,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 13,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 14,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Texture {
            multisampled: false,
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 15,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 16,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 4,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
        wgpu::BindGroupLayoutEntry {
          binding: 17,
          visibility: wgpu::ShaderStages::COMPUTE,
          ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
          },
          count: None,
        },
      ],
    });
    let module = dev.create_shader_module(wgpu::ShaderModuleDescriptor {
      label: Some("gate_deco_shader"),
      source: wgpu::ShaderSource::Wgsl(DECO_SHADER.into()),
    });
    let pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
      label: Some("gate_deco_pipeline_layout"),
      bind_group_layouts: &[Some(&layout)],
      immediate_size: 0,
    });
    let pipeline = dev.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
      label: Some("gate_deco_pipeline"),
      layout: Some(&pl),
      vertex: wgpu::VertexState {
        module: &module,
        entry_point: Some("vs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        buffers: &[],
      },
      primitive: wgpu::PrimitiveState {
        topology: wgpu::PrimitiveTopology::TriangleStrip,
        cull_mode: None,
        ..Default::default()
      },
      depth_stencil: Some(wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth32Float,
        depth_write_enabled: Some(true),
        depth_compare: Some(wgpu::CompareFunction::Less),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
      }),
      multisample: wgpu::MultisampleState::default(),
      fragment: Some(wgpu::FragmentState {
        module: &module,
        entry_point: Some("fs_main"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        targets: &[Some(wgpu::ColorTargetState {
          format,
          blend: None,
          write_mask: wgpu::ColorWrites::ALL,
        })],
      }),
      multiview_mask: None,
      cache: None,
    });
    let cull_pl = dev.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
      label: Some("gate_deco_cull_pipeline_layout"),
      bind_group_layouts: &[Some(&cull_layout)],
      immediate_size: 0,
    });
    let cull_pipeline = dev.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
      label: Some("gate_deco_cull"),
      layout: Some(&cull_pl),
      module: &module,
      entry_point: Some("cs_cull"),
      compilation_options: wgpu::PipelineCompilationOptions::default(),
      cache: None,
    });
    self.layout = Some(layout);
    self.cull_layout = Some(cull_layout);
    self.pipeline = Some(pipeline);
    self.cull_pipeline = Some(cull_pipeline);
    self.format = Some(format);
  }
}
