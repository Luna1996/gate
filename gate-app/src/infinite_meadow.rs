use std::sync::Arc;

use gate_voxel::{
  CHUNK_SIZE, ChunkCoord, ChunkSource, ChunkTree, DecoParams, Decoration, Detail, PaletteEntry,
  PaletteId, VolumeGrid,
};
use glam::{IVec3, Vec3};

use crate::mc::voxel::voxel_face_decos;
use crate::vox_scene::VoxSceneInfo;

pub const WORLD: &str = "infinite_meadow";
pub const VOXELS_PER_METER: f32 = 16.0;
pub(crate) const FULL_CHUNKS: i32 = 2;
pub(crate) const FINE_CHUNKS: i32 = 4;
pub(crate) const COARSE_RADIUS: i32 = 8;
const WINDOW_CHUNKS: i32 = COARSE_RADIUS + 2;
const CONTENT_Y: (i32, i32) = (1024, 1536);
const MIN_HEIGHT: i32 = 1120;
const MAX_HEIGHT: i32 = 1420;
const DIRT_DEPTH: i32 = 4;
const FOLIAGE: u8 = 2;
const DIRT_ID: PaletteId = PaletteId(5);
const STONE_ID: PaletteId = PaletteId(6);

const GRASS_COLORS: [[u8; 3]; 4] = [[78, 128, 48], [88, 138, 54], [68, 116, 44], [97, 144, 61]];
const DIRT_COLOR: [u8; 3] = [94, 68, 46];
const STONE_COLOR: [u8; 3] = [116, 116, 112];

fn lattice(x: i32, z: i32) -> f32 {
  let mut h = (x as u32).wrapping_mul(0x9e3779b1) ^ (z as u32).wrapping_mul(0x85ebca6b);
  h ^= h >> 15;
  h = h.wrapping_mul(0x2c1b3c6d);
  h ^= h >> 12;
  h = h.wrapping_mul(0x297a2d39);
  h ^= h >> 15;
  (h & 0xffffff) as f32 / 16_777_215.0
}

fn smooth(t: f32) -> f32 {
  t * t * (3.0 - 2.0 * t)
}

fn value_noise(x: f32, z: f32) -> f32 {
  let x0 = x.floor() as i32;
  let z0 = z.floor() as i32;
  let fx = smooth(x - x0 as f32);
  let fz = smooth(z - z0 as f32);
  let a = lattice(x0, z0);
  let b = lattice(x0 + 1, z0);
  let c = lattice(x0, z0 + 1);
  let d = lattice(x0 + 1, z0 + 1);
  let top = a + (b - a) * fx;
  let bottom = c + (d - c) * fx;
  top + (bottom - top) * fz
}

pub fn height_voxels(wx: i32, wz: i32) -> i32 {
  let x = wx as f32;
  let z = wz as f32;
  let n = value_noise(x / 1900.0, z / 1900.0) * 0.58
    + value_noise(x / 760.0 + 31.7, z / 760.0 - 12.4) * 0.30
    + value_noise(x / 300.0 - 7.1, z / 300.0 + 5.6) * 0.12;
  (MIN_HEIGHT as f32 + n * (MAX_HEIGHT - MIN_HEIGHT) as f32)
    .round()
    .clamp(MIN_HEIGHT as f32, MAX_HEIGHT as f32) as i32
}

fn grass_variant(wx: i32, wz: i32) -> usize {
  let n = value_noise(wx as f32 / 420.0 + 101.3, wz as f32 / 420.0 - 47.2);
  ((n * 4.0).floor() as i32).clamp(0, 3) as usize
}

fn palette_entries() -> Vec<(PaletteId, PaletteEntry)> {
  let mut out = Vec::with_capacity(6);
  for (i, color) in GRASS_COLORS.iter().enumerate() {
    out.push((
      PaletteId(1 + i as u16),
      PaletteEntry { color: *color, roughness: 235, foliage: FOLIAGE, ..Default::default() },
    ));
  }
  out.push((DIRT_ID, PaletteEntry { color: DIRT_COLOR, roughness: 235, ..Default::default() }));
  out.push((STONE_ID, PaletteEntry { color: STONE_COLOR, roughness: 235, ..Default::default() }));
  out
}

pub struct MeadowSource {
  voxels_per_meter: f32,
  palette: Vec<(PaletteId, PaletteEntry)>,
}

impl MeadowSource {
  fn new(voxels_per_meter: f32) -> Self {
    Self { voxels_per_meter, palette: palette_entries() }
  }
}

impl ChunkSource for MeadowSource {
  fn content_y_range(&self) -> Option<(i32, i32)> {
    Some(CONTENT_Y)
  }

  fn palette_log(&self, from: usize) -> Vec<(PaletteId, PaletteEntry)> {
    let from = from.min(self.palette.len());
    self.palette[from..].to_vec()
  }

  fn produce(
    &self,
    vol: usize,
    coord: ChunkCoord,
    detail: Detail,
    _scratch: &mut VolumeGrid,
  ) -> Option<ChunkTree> {
    if vol != 0 {
      return None;
    }
    let c = coord.0;
    let base_wx = c.x * CHUNK_SIZE;
    let base_wy = c.y * CHUNK_SIZE;
    let base_wz = c.z * CHUNK_SIZE;
    let full = detail == Detail::FULL;
    let params = DecoParams::of_foliage(FOLIAGE).in_voxels(self.voxels_per_meter);
    let mut tree = ChunkTree::empty();
    let mut decos: Vec<Decoration> = Vec::new();
    let mut any = false;
    const G: i32 = CHUNK_SIZE + 2;
    let mut heights = vec![0i32; (G * G) as usize];
    for lz in -1..=CHUNK_SIZE {
      for lx in -1..=CHUNK_SIZE {
        heights[((lz + 1) * G + lx + 1) as usize] = height_voxels(base_wx + lx, base_wz + lz);
      }
    }
    let hat = |lx: i32, lz: i32| heights[((lz + 1) * G + lx + 1) as usize];
    for bz in 0..16 {
      let z0 = bz * 16;
      for bx in 0..16 {
        let x0 = bx * 16;
        let mut h_min = i32::MAX;
        for lz in z0..z0 + 16 {
          for lx in x0..x0 + 16 {
            h_min = h_min.min(hat(lx, lz));
          }
        }
        let start_wy =
          (base_wy + (((h_min - 1 - base_wy).max(0)) / 16) * 16).min(base_wy + CHUNK_SIZE);
        for by in 0..((start_wy - base_wy) / 16) {
          tree.fill_brick([x0, by * 16, z0], 16, STONE_ID);
          any = true;
        }
        for lz in z0..z0 + 16 {
          let wz = base_wz + lz;
          for lx in x0..x0 + 16 {
            let wx = base_wx + lx;
            let top = hat(lx, lz) - 1;
            if top < base_wy {
              continue;
            }
            let variant = grass_variant(wx, wz);
            let grass = PaletteId(1 + variant as u16);
            let y0 = (start_wy - base_wy).max(0);
            let y_end = (top - base_wy).min(CHUNK_SIZE - 1);
            for y in y0..=y_end {
              let depth = top - (base_wy + y);
              let palette = if depth == 0 {
                grass
              } else if depth < DIRT_DEPTH {
                DIRT_ID
              } else {
                STONE_ID
              };
              tree.set_voxel(lx, y, lz, palette);
              any = true;
            }
            if !full || top >= base_wy + CHUNK_SIZE {
              continue;
            }
            let top_l = top - base_wy;
            let color = GRASS_COLORS[variant];
            let cell = [lx & 15, top_l & 15, lz & 15];
            let org = [lx - cell[0], top_l - cell[1], lz - cell[2]];
            let sxm = i32::from(hat(lx - 1, lz) > top);
            let sxp = i32::from(hat(lx + 1, lz) > top);
            let szm = i32::from(hat(lx, lz - 1) > top);
            let szp = i32::from(hat(lx, lz + 1) > top);
            let dx = sxm - sxp;
            let dz = szm - szp;
            let inv = 1.0 / ((dx * dx + 1 + dz * dz) as f32).sqrt();
            let normal = [dx as f32 * inv, inv, dz as f32 * inv];
            let mut normal_at = |_cell: [i32; 3]| normal;
            voxel_face_decos(org, cell, 2, &params, color, &mut normal_at, &mut decos);
            for (face_i, dx, dz) in [(0usize, 1i32, 0i32), (1, -1, 0), (4, 0, 1), (5, 0, -1)] {
              if hat(lx + dx, lz + dz) >= hat(lx, lz) {
                continue;
              }
              let mut normal_at = |_cell: [i32; 3]| normal;
              voxel_face_decos(org, cell, face_i, &params, color, &mut normal_at, &mut decos);
            }
          }
        }
      }
    }
    for bz in 0..16 {
      for bx in 0..16 {
        let mut top_block = -1i32;
        let mut surface_bits = 0u32;
        for lz in bz * 16..bz * 16 + 16 {
          for lx in bx * 16..bx * 16 + 16 {
            let top = hat(lx, lz) - 1;
            if top < base_wy {
              continue;
            }
            let t = (top - base_wy).min(CHUNK_SIZE - 1);
            top_block = top_block.max(t / 16);
            if top < base_wy + CHUNK_SIZE {
              surface_bits |= 1u32 << (t / 16);
            }
          }
        }
        if top_block < 0 {
          continue;
        }
        let bi = (bx + bz * 16) as usize;
        for by in 0..=top_block {
          tree.set_block_solid(bi + by as usize * 256, true);
        }
        for by in 0..16 {
          if (surface_bits >> by) & 1 != 0 {
            tree.set_block_foliage(bi + by as usize * 256, FOLIAGE);
          }
        }
      }
    }
    if !any {
      return None;
    }
    if !decos.is_empty() {
      tree.set_decorations(decos);
    }
    Some(tree)
  }

  fn clone_as_any(self: Arc<Self>) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
    Some(self)
  }
}

pub fn camera() -> (Vec3, Vec3) {
  let h = height_voxels(128, 128) as f32;
  let eye = Vec3::new(128.0, h + 48.0, 128.0);
  let target = Vec3::new(eye.x + 300.0, eye.y - 36.0, eye.z + 420.0);
  (eye, target)
}

pub fn eye_ok(eye: Vec3) -> bool {
  let wx = eye.x.floor() as i32;
  let wz = eye.z.floor() as i32;
  let ground = height_voxels(wx, wz) as f32;
  eye.y > ground + 8.0 && eye.y < CONTENT_Y.1 as f32 + 512.0
}

pub fn build(grid: &mut VolumeGrid, cam_eye: IVec3) -> (VoxSceneInfo, Arc<MeadowSource>) {
  let vpm = VOXELS_PER_METER;
  grid.set_voxel_per_meter(vpm);
  let source = Arc::new(MeadowSource::new(vpm));
  for (id, entry) in &source.palette {
    grid.palette_mut().set(*id, *entry);
  }
  let c = cam_eye.div_euclid(IVec3::splat(CHUNK_SIZE));
  let lo_c = CONTENT_Y.0.div_euclid(CHUNK_SIZE);
  let hi_c = (CONTENT_Y.1 + CHUNK_SIZE - 1).div_euclid(CHUNK_SIZE);
  let rows = (hi_c - lo_c).max(1);
  let win = WINDOW_CHUNKS;
  grid.set_stream_window(Some((
    IVec3::new(c.x - win, lo_c, c.z - win),
    IVec3::new(win * 2 + 1, rows, win * 2 + 1),
  )));
  grid.set_coverage_r(win as f32 * CHUNK_SIZE as f32);
  grid.set_attach_far(false);
  let half = IVec3::splat((win + 1) * CHUNK_SIZE);
  let center = c * CHUNK_SIZE;
  (
    VoxSceneInfo {
      aabb_min: center - half,
      aabb_max: center + half,
      instances_used: 0,
      voxels_written: 0,
      voxels_dropped: 0,
    },
    source,
  )
}
