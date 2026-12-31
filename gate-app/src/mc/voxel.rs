use std::collections::HashMap;
use std::sync::Arc;

use gate_voxel::{
  DecoVoxels, Decoration, PaletteEntry, PaletteFlags, PaletteId, PbrOverrides, override_byte,
};

use super::assets::Assets;
use super::material::Pool;
use super::model::{self, Face, Rot, SubModel};
use super::world::BlockState;

pub const CELLS: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mat {
  pub roughness: u8,
  pub emissive: u8,
  pub transmission: u8,
  pub metallic: u8,
  pub fluid: bool,
  pub pbr: Option<u16>,
  pub foliage: u8,
}

impl Mat {
  fn entry(self, color: [u8; 3]) -> PaletteEntry {
    let mut flags = PaletteFlags::default();
    if self.transmission > 0 {
      flags = flags.union(PaletteFlags::TRANSMISSIVE);
    }
    if self.fluid {
      flags = flags.union(PaletteFlags::FLUID);
    }
    if let Some(asset) = self.pbr {
      let ov = PbrOverrides {
        roughness: override_byte(self.roughness as f32 / 255.0),
        metallic: override_byte(self.metallic as f32 / 255.0),
        emissive: 0,
        transmission: 0,
        specular: 0,
      };
      let mut entry = PaletteEntry::pbr(asset, ov, flags);
      entry.foliage = self.foliage;
      return entry;
    }
    PaletteEntry {
      color,
      roughness: self.roughness,
      emissive: self.emissive,
      transmission: self.transmission,
      flags,
      metallic: self.metallic,
      foliage: self.foliage,
    }
  }
}

pub struct PbrMap {
  slots: HashMap<String, u16>,
}

impl PbrMap {
  pub fn new(ids: &[String]) -> Self {
    let slots = ids
      .iter()
      .enumerate()
      .map(|(i, id)| (id.clone(), gate_render::MC_ASSET_BASE + i as u16))
      .collect();
    Self { slots }
  }

  pub fn slot_for_texture(&self, path: &str) -> Option<u16> {
    self.slots.get(path).copied()
  }
}

fn representative_face(subs: &[SubModel]) -> Option<&Face> {
  const ORDER: [usize; 6] = [2, 3, 4, 5, 1, 0];
  for sub in subs {
    for el in &sub.elements {
      for i in ORDER {
        if let Some(face) = el.faces[i].as_ref() {
          return Some(face);
        }
      }
    }
  }
  None
}

#[derive(Debug, Clone)]
pub enum Fill {
  Brick { off: [i32; 3], extent: i32, id: PaletteId },
  Mask { off: [i32; 3], inside: u64, id: PaletteId },
}

impl Fill {
  pub fn id(&self) -> PaletteId {
    match self {
      Fill::Brick { id, .. } | Fill::Mask { id, .. } => *id,
    }
  }
}

pub struct BlockPlan {
  pub rep: PaletteId,
  pub fills: Vec<Fill>,
  pub foliage: u8,
  pub foliage_rgb: [u8; 3],
  pub face_solid: [[u64; 4]; 6],
  pub face_normal_solid: [[u64; 4]; 6],
  pub face_colors: Box<[u8]>,
  pub occludes: bool,
}

pub fn cells_of(
  assets: &Assets,
  pool: &Pool,
  st: &BlockState,
  pbr: &PbrMap,
) -> Option<Box<[PaletteId; CELLS]>> {
  let subs: Vec<SubModel> = model::resolve(assets, st)?;
  let mut mat = material_of(st);
  let tint = tint_of(st);
  if tint.is_none()
    && mat.emissive == 0
    && mat.transmission == 0
    && let Some(face) = representative_face(&subs)
    && face.tex.opaque
  {
    mat.pbr = pbr.slot_for_texture(&face.tex.path);
  }
  let mut cells = [PaletteId::AIR; CELLS];
  for sub in &subs {
    let base = raster(&sub.elements, mat, tint, pool);
    let rot = match sub.rot {
      Rot { x: 0, y: 0 } => base,
      r => rotate(&base, r),
    };
    for i in 0..CELLS {
      if !rot[i].is_air() {
        cells[i] = rot[i];
      }
    }
  }
  (!cells.iter().all(|c| c.is_air())).then_some(Box::new(cells))
}

pub const LEAF_VARIANTS: u32 = 16;
pub const LEAF_NO_CARVE: u32 = u32::MAX;

pub fn plan(
  assets: &Assets,
  pool: &Pool,
  st: &BlockState,
  pbr: &PbrMap,
  variant: u32,
) -> Option<Arc<BlockPlan>> {
  let mat = material_of(st);
  let foliage = mat.foliage;
  let mut cells = cells_of(assets, pool, st, pbr)?;
  if foliage == 1 {
    if variant != LEAF_NO_CARVE {
      carve_leaf(&mut cells, variant);
    }
    if cells.iter().all(|c| c.is_air()) {
      return None;
    }
  }
  let rep = rep_of(&cells[..]).unwrap_or(PaletteId::AIR);
  let mut foliage_rgb = [0u8; 3];
  if foliage != 0 {
    let color = if foliage == 1 {
      pool.color(rep)
    } else {
      let subs = model::resolve(assets, st)?;
      let tint = tint_of(st);
      let raw = foliage_color(&subs, tint);
      let luma = raw[0] as f32 * 0.30 + raw[1] as f32 * 0.59 + raw[2] as f32 * 0.11;
      std::array::from_fn(|i| ((luma + (raw[i] as f32 - luma) * 1.45).clamp(0.0, 255.0)) as u8)
    };
    foliage_rgb = color;
  }
  let (face_solid, face_normal_solid) = face_solid_masks(&cells, pool);
  let face_colors = if foliage != 0 { face_colors_of(&cells, pool) } else { Box::default() };
  Some(Arc::new(BlockPlan {
    rep,
    fills: if foliage == 1 { fills_mask_of(&cells) } else { fills_of(&cells) },
    foliage,
    foliage_rgb,
    face_solid,
    face_normal_solid,
    face_colors,
    occludes: true,
  }))
}

fn face_coord(face: usize, u: i32, v: i32) -> (i32, i32, i32) {
  match face {
    0 => (15, u, v),
    1 => (0, u, v),
    2 => (u, 15, v),
    3 => (u, 0, v),
    4 => (u, v, 15),
    _ => (u, v, 0),
  }
}

fn face_solid_masks(cells: &[PaletteId; CELLS], pool: &Pool) -> ([[u64; 4]; 6], [[u64; 4]; 6]) {
  let mut solid = [[0u64; 4]; 6];
  let mut normal = [[0u64; 4]; 6];
  for v in 0..16 {
    for u in 0..16 {
      let bit = (v * 16 + u) as usize;
      for (f, mask) in solid.iter_mut().enumerate() {
        let (x, y, z) = face_coord(f, u, v);
        let id = cells[idx(x, y, z)];
        if !id.is_air() {
          mask[bit / 64] |= 1u64 << (bit % 64);
          if !pool.flags(id).contains(PaletteFlags::FLUID.union(PaletteFlags::TRANSMISSIVE)) {
            normal[f][bit / 64] |= 1u64 << (bit % 64);
          }
        }
      }
    }
  }
  (solid, normal)
}

fn face_colors_of(cells: &[PaletteId; CELLS], pool: &Pool) -> Box<[u8]> {
  let mut colors = vec![0u8; 6 * 256 * 3];
  let mut reps: [Option<PaletteId>; 64] = [None; 64];
  let mut buf = [PaletteId::AIR; 64];
  for bz in 0..4 {
    for by in 0..4 {
      for bx in 0..4 {
        for z in 0..4 {
          for y in 0..4 {
            for x in 0..4 {
              buf[(z * 16 + y * 4 + x) as usize] = cells[idx(bx * 4 + x, by * 4 + y, bz * 4 + z)];
            }
          }
        }
        reps[(bx + by * 4 + bz * 16) as usize] = rep_of(&buf);
      }
    }
  }
  for face in 0..6 {
    for v in 0..16 {
      for u in 0..16 {
        let (x, y, z) = face_coord(face, u, v);
        let Some(id) = reps[((x / 4) + (y / 4) * 4 + (z / 4) * 16) as usize] else {
          continue;
        };
        let off = (face * 256 + v as usize * 16 + u as usize) * 3;
        colors[off..off + 3].copy_from_slice(&pool.color(id));
      }
    }
  }
  colors.into_boxed_slice()
}

#[inline]
pub fn idx(x: i32, y: i32, z: i32) -> usize {
  (y * 256 + z * 16 + x) as usize
}

fn raster(
  elements: &[model::Element],
  mat: Mat,
  tint: Option<[u8; 3]>,
  pool: &Pool,
) -> [PaletteId; CELLS] {
  let mut cells = [PaletteId::AIR; CELLS];
  for el in elements {
    let (lo, hi) = spans(el.from, el.to);
    if (0..3).any(|a| hi[a] <= lo[a]) {
      continue;
    }
    let avg = element_avg(el, tint).map(|c| pool.intern(mat.entry(c)));
    for y in lo[1]..hi[1] {
      for z in lo[2]..hi[2] {
        for x in lo[0]..hi[0] {
          let touching =
            [y == lo[1], y + 1 == hi[1], z == lo[2], z + 1 == hi[2], x == lo[0], x + 1 == hi[0]];
          let face =
            model::FACE_PRIORITY.iter().copied().find(|f| touching[*f] && el.faces[*f].is_some());
          let id = match face {
            Some(f) => {
              match sample_face(el.faces[f].as_ref().expect("已判非空"), f, [x, y, z], el, tint)
              {
                Some(c) => pool.intern(mat.entry(c)),
                None => continue,
              }
            }
            None => match avg {
              Some(id) => id,
              None => continue,
            },
          };
          cells[idx(x, y, z)] = id;
        }
      }
    }
  }
  cells
}

fn span3(v: [f32; 3]) -> [i32; 3] {
  std::array::from_fn(|i| v[i].round() as i32)
}

fn spans(from: [f32; 3], to: [f32; 3]) -> ([i32; 3], [i32; 3]) {
  let mut lo = span3(from);
  let mut hi = span3(to);
  for i in 0..3 {
    hi[i] = hi[i].max(lo[i] + 1);
    lo[i] = lo[i].clamp(0, 16);
    hi[i] = hi[i].clamp(0, 16);
  }
  (lo, hi)
}

fn sample_face(
  f: &Face,
  dir: usize,
  p: [i32; 3],
  el: &model::Element,
  tint: Option<[u8; 3]>,
) -> Option<[u8; 3]> {
  let tint = if f.tint.is_some() { tint } else { None };
  let (lo, hi) = spans(el.from, el.to);
  let (au, av) = match dir {
    0 | 1 => (0usize, 2usize),
    2 | 3 => (0, 1),
    _ => (2, 1),
  };
  let fu = frac(p[au], lo[au], hi[au]);
  let fv = frac(p[av], lo[av], hi[av]);
  let uv = f.uv;
  let (mut u, mut v) = (lerp(uv[0], uv[2], fu), lerp(uv[1], uv[3], fv));
  let (lu, hu) = (uv[0].min(uv[2]), uv[0].max(uv[2]));
  let (lv, hv) = (uv[1].min(uv[3]), uv[1].max(uv[3]));
  (u, v) = match f.rot {
    90 => (lu + (hv - v), lv + (u - lu)),
    180 => (hu - (u - lu), hv - (v - lv)),
    270 => (lu + (v - lv), lv + (hu - u)),
    _ => (u, v),
  };
  let texel = f.tex.sample(u.clamp(0.0, 15.999) / 16.0, v.clamp(0.0, 15.999) / 16.0);
  if texel[3] == 0 {
    return None;
  }
  let mut c = [texel[0], texel[1], texel[2]];
  if let Some(t) = tint {
    for i in 0..3 {
      c[i] = ((c[i] as u32 * t[i] as u32) / 255) as u8;
    }
  }
  Some(c)
}

fn frac(c: i32, lo: i32, hi: i32) -> f32 {
  let span = (hi - lo) as f32;
  if span <= 0.0 { 0.5 } else { ((c as f32 + 0.5) - lo as f32) / span }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
  a + (b - a) * t
}

fn element_avg(el: &model::Element, tint: Option<[u8; 3]>) -> Option<[u8; 3]> {
  let (mut acc, mut n) = ([0u32; 3], 0u32);
  for f in el.faces.iter().flatten() {
    let mut c = f.tex.avg;
    if let (Some(t), true) = (tint, f.tint.is_some()) {
      for i in 0..3 {
        c[i] = ((c[i] as u32 * t[i] as u32) / 255) as u8;
      }
    }
    for i in 0..3 {
      acc[i] += c[i] as u32;
    }
    n += 1;
  }
  (n > 0).then(|| std::array::from_fn(|i| (acc[i] / n) as u8))
}

fn foliage_color(subs: &[SubModel], tint: Option<[u8; 3]>) -> [u8; 3] {
  let mut best: Option<([u8; 3], f32)> = None;
  for sub in subs {
    for el in &sub.elements {
      for f in el.faces.iter().flatten() {
        let mut c = f.tex.avg;
        if f.tint.is_some()
          && let Some(tt) = tint
        {
          for i in 0..3 {
            c[i] = ((c[i] as u32 * tt[i] as u32) / 255) as u8;
          }
        }
        let score = c[1] as f32 * 2.0 - c[0] as f32 - c[2] as f32;
        if best.is_none_or(|(_, b)| score > b) {
          best = Some((c, score));
        }
      }
    }
  }
  best.map_or([0, 0, 0], |(c, _)| c)
}

pub fn fills_of(cells: &[PaletteId; CELLS]) -> Vec<Fill> {
  let mut out = Vec::new();
  let mut buf = [PaletteId::AIR; 64];
  for by in 0..4 {
    for bz in 0..4 {
      for bx in 0..4 {
        let off = [bx * 4, by * 4, bz * 4];
        for z in 0..4 {
          for y in 0..4 {
            for x in 0..4 {
              buf[(z * 16 + y * 4 + x) as usize] = cells[idx(off[0] + x, off[1] + y, off[2] + z)];
            }
          }
        }
        if let Some(id) = rep_of(&buf) {
          out.push(Fill::Brick { off, extent: 4, id });
        }
      }
    }
  }
  if out.len() == 64
    && out.iter().all(|f| matches!(f, Fill::Brick { id, .. } if *id == out[0].id()))
  {
    return vec![Fill::Brick { off: [0, 0, 0], extent: 16, id: out[0].id() }];
  }
  out
}

fn carve_leaf(cells: &mut [PaletteId; CELLS], variant: u32) {
  let mut colors: Vec<PaletteId> = Vec::new();
  for c in cells.iter() {
    if !c.is_air() && !colors.contains(c) {
      colors.push(*c);
    }
  }
  let Some(first) = colors.first().copied() else {
    return;
  };
  let mut out = [PaletteId::AIR; CELLS];
  let seed = variant.wrapping_mul(0x9e3779b9) ^ 0x85ebca6b;
  for y in 0..16 {
    for z in 0..16 {
      for x in 0..16 {
        let mut h = seed
          ^ (x as u32).wrapping_mul(0x27d4eb2d)
          ^ (y as u32).wrapping_mul(0x165667b1)
          ^ (z as u32).wrapping_mul(0x9e3779b1);
        h ^= h >> 15;
        h = h.wrapping_mul(0x2c1b3c6d);
        h ^= h >> 12;
        if h & 0xFF < 156 {
          out[idx(x, y, z)] = colors[((h >> 8) as usize) % colors.len()];
        }
      }
    }
  }
  if out.iter().all(|c| c.is_air()) {
    out[idx(8, 8, 8)] = first;
  }
  *cells = out;
}

fn fills_mask_of(cells: &[PaletteId; CELLS]) -> Vec<Fill> {
  let mut out = Vec::new();
  let mut buf = [PaletteId::AIR; 64];
  for by in 0..4 {
    for bz in 0..4 {
      for bx in 0..4 {
        let off = [bx * 4, by * 4, bz * 4];
        let mut inside = 0u64;
        for z in 0..4 {
          for y in 0..4 {
            for x in 0..4 {
              let p = cells[idx(off[0] + x, off[1] + y, off[2] + z)];
              let bit = (z * 16 + y * 4 + x) as usize;
              buf[bit] = p;
              if !p.is_air() {
                inside |= 1u64 << bit;
              }
            }
          }
        }
        if inside != 0 {
          let id = rep_of(&buf).unwrap_or(PaletteId::AIR);
          out.push(Fill::Mask { off, inside, id });
        }
      }
    }
  }
  out
}

pub fn rep_of(cells: &[PaletteId]) -> Option<PaletteId> {
  let mut tally: Vec<(PaletteId, u32)> = Vec::with_capacity(8);
  for c in cells.iter().filter(|c| !c.is_air()) {
    match tally.iter_mut().find(|(id, _)| id == c) {
      Some(slot) => slot.1 += 1,
      None => tally.push((*c, 1)),
    }
  }
  tally.into_iter().max_by_key(|(id, n)| (*n, std::cmp::Reverse(id.0))).map(|(id, _)| id)
}

fn mix32(mut h: u32) -> u32 {
  h ^= h >> 16;
  h = h.wrapping_mul(0x7feb352d);
  h ^= h >> 15;
  h = h.wrapping_mul(0x846ca68b);
  h ^= h >> 16;
  h
}

pub fn block_seed(bx: i32, by: i32, bz: i32, kind: u8) -> u32 {
  mix32(
    (bx as u32).wrapping_mul(0x9e3779b1)
      ^ (by as u32).wrapping_mul(0x85ebca6b)
      ^ (bz as u32).wrapping_mul(0xc2b2ae35)
      ^ (kind as u32).wrapping_mul(0x27d4eb2f),
  )
}

const BLOCK_FACE_DIRS: [[i32; 3]; 6] =
  [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

fn face_axes(face: usize) -> (usize, usize) {
  match face {
    0 | 1 => (1, 2),
    2 | 3 => (0, 2),
    _ => (0, 1),
  }
}

fn face_cell(face: usize, u: i32, v: i32) -> [i32; 3] {
  match face {
    0 => [15, u, v],
    1 => [0, u, v],
    2 => [u, 15, v],
    3 => [u, 0, v],
    4 => [u, v, 15],
    _ => [u, v, 0],
  }
}

fn unit4(v: u32) -> f32 {
  (v & 0xFFFF) as f32 / 65535.0 * 2.0 - 1.0
}

fn norm3(v: [f32; 3]) -> [f32; 3] {
  let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
  [v[0] / l, v[1] / l, v[2] / l]
}

pub struct DecoFace<'a> {
  pub org: [i32; 3],
  pub face: usize,
  pub solid: &'a [u64; 4],
  pub colors: &'a [u8],
  pub seed: u32,
  pub base: [u8; 3],
}

pub fn implicit_normal(
  root: [i32; 3],
  mut solid: impl FnMut([i32; 3], [i32; 3]) -> bool,
) -> [f32; 3] {
  let mut sn = [0.0f32; 3];
  let mut sp = [0.0f32; 3];
  for axis in 0..3 {
    let mut pos = root;
    pos[axis] += 1;
    sp[axis] = if solid(pos, root) { 1.0 } else { 0.0 };
    let mut neg = root;
    neg[axis] -= 1;
    sn[axis] = if solid(neg, root) { 1.0 } else { 0.0 };
  }
  let d = [sn[0] - sp[0], sn[1] - sp[1], sn[2] - sp[2]];
  if d[0] * d[0] + d[1] * d[1] + d[2] * d[2] > 0.0 {
    return norm3(d);
  }
  let air_pos = [1.0 - sp[0], 1.0 - sp[1], 1.0 - sp[2]];
  let air_neg = [1.0 - sn[0], 1.0 - sn[1], 1.0 - sn[2]];
  let air = [air_pos[0] + air_neg[0], air_pos[1] + air_neg[1], air_pos[2] + air_neg[2]];
  if air[0] + air[1] + air[2] <= 0.0 {
    return [0.0, 1.0, 0.0];
  }
  let axis = if air[0] > air[1] && air[0] >= air[2] {
    0
  } else if air[2] > air[1] && air[2] > air[0] {
    2
  } else {
    1
  };
  let mut n = [0.0f32; 3];
  n[axis] = if air_pos[axis] > 0.0 { 1.0 } else { -1.0 };
  n
}

fn face_point(face: usize, u: f32, v: f32) -> [f32; 3] {
  let (ua, va) = face_axes(face);
  let axis = face / 2;
  let mut local = [0.0f32; 3];
  local[ua] = u;
  local[va] = v;
  local[axis] = if face.is_multiple_of(2) { 16.0 } else { 0.0 };
  local
}

struct RootSpec {
  face: usize,
  pos: [f32; 3],
  normal: [f32; 3],
  color: [u8; 3],
  seed: u32,
  h2: u32,
  h3: u32,
}

fn push_root(out: &mut Vec<Decoration>, params: &DecoVoxels, r: &RootSpec) {
  let RootSpec { face, pos, normal, color, seed, h2, h3 } = *r;
  let dir = norm3([
    normal[0] + unit4(h2) * params.spread,
    normal[1] + unit4(h2 >> 16) * params.spread,
    normal[2] + unit4(h3 >> 16) * params.spread,
  ]);
  let thickness = params.thickness.max(0.05);
  let size = thickness * (0.78 + 0.44 * ((h3 & 0xFF) as f32 / 255.0));
  let base_cells = (params.length.max(0.05) / thickness).max(1.0);
  let cells = (base_cells * (0.65 + 0.70 * (((h3 >> 8) & 0xFF) as f32 / 255.0))).round().max(1.0);
  let len = cells * size;
  out.push(Decoration { face: face as u8, pos, dir, normal, color, size, len, seed });
}

pub fn face_decos(
  f: &DecoFace<'_>,
  params: &DecoVoxels,
  normal_at: &mut dyn FnMut([i32; 3]) -> [f32; 3],
  out: &mut Vec<Decoration>,
) {
  let face = f.face;
  let n = BLOCK_FACE_DIRS[face];
  for cv in 0..16 {
    for cu in 0..16 {
      let bit = (cv * 16 + cu) as usize;
      if (f.solid[bit / 64] >> (bit % 64)) & 1 == 0 {
        continue;
      }
      let h = mix32(
        f.seed
          ^ (face as u32 + 1).wrapping_mul(0x9e3779b9)
          ^ (cu as u32).wrapping_mul(0x85ebca6b)
          ^ (cv as u32).wrapping_mul(0xc2b2ae35)
          ^ 0x51ed270b,
      );
      let roots = params.cell_roots(h & 0xFF);
      if roots == 0 {
        continue;
      }
      let normal = normal_at(face_cell(face, cu, cv));
      let off = (cv * 16 + cu) as usize * 3;
      let color = if off + 3 > f.colors.len() {
        f.base
      } else {
        [f.colors[off], f.colors[off + 1], f.colors[off + 2]]
      };
      for layer in 0..roots {
        let hr = if layer == 0 {
          h
        } else {
          mix32(h ^ layer.wrapping_mul(0x9e3779b9).wrapping_add(0x7f4a7c15))
        };
        let h2 = mix32(hr.wrapping_add(0x7f4a7c15));
        let h3 = mix32(h2.wrapping_add(0x165667b1));
        let fu = ((cu as f32 + 0.5) + unit4(hr) * 0.38).clamp(0.2, 15.8);
        let fv = ((cv as f32 + 0.5) + unit4(hr >> 16) * 0.38).clamp(0.2, 15.8);
        let local = face_point(face, fu, fv);
        let pos = [
          f.org[0] as f32 + local[0] + n[0] as f32 * 0.15,
          f.org[1] as f32 + local[1] + n[1] as f32 * 0.15,
          f.org[2] as f32 + local[2] + n[2] as f32 * 0.15,
        ];
        push_root(out, params, &RootSpec { face, pos, normal, color, seed: hr, h2, h3 });
      }
    }
  }
}

pub fn voxel_face_decos(
  org: [i32; 3],
  cell: [i32; 3],
  face: usize,
  params: &DecoVoxels,
  color: [u8; 3],
  normal_at: &mut dyn FnMut([i32; 3]) -> [f32; 3],
  out: &mut Vec<Decoration>,
) {
  let n = BLOCK_FACE_DIRS[face];
  let (ua, va) = face_axes(face);
  let axis = face / 2;
  let seed = mix32(
    ((org[0] + cell[0]) as u32).wrapping_mul(0x9e3779b1)
      ^ ((org[1] + cell[1]) as u32).wrapping_mul(0x85ebca6b)
      ^ ((org[2] + cell[2]) as u32).wrapping_mul(0xc2b2ae35)
      ^ ((face as u32 + 1).wrapping_mul(0x27d4eb2f)),
  );
  let h = mix32(seed ^ 0x51ed270b);
  let roots = params.cell_roots(h & 0xFF);
  if roots == 0 {
    return;
  }
  let normal = normal_at(cell);
  for layer in 0..roots {
    let hr = if layer == 0 {
      h
    } else {
      mix32(h ^ layer.wrapping_mul(0x9e3779b9).wrapping_add(0x7f4a7c15))
    };
    let h2 = mix32(hr.wrapping_add(0x7f4a7c15));
    let h3 = mix32(h2.wrapping_add(0x165667b1));
    let mut pos = [0.0f32; 3];
    pos[ua] = org[ua] as f32 + cell[ua] as f32 + 0.5 + unit4(h2) * 0.38;
    pos[va] = org[va] as f32 + cell[va] as f32 + 0.5 + unit4(h2 >> 16) * 0.38;
    pos[axis] = org[axis] as f32 + cell[axis] as f32 + if n[axis] > 0 { 1.0 } else { 0.0 };
    for k in 0..3 {
      pos[k] += n[k] as f32 * 0.15;
    }
    push_root(out, params, &RootSpec { face, pos, normal, color, seed: hr, h2, h3 });
  }
}

fn rotate(src: &[PaletteId; CELLS], r: Rot) -> [PaletteId; CELLS] {
  let step = |s: &[PaletteId; CELLS], f: fn(i32, i32, i32) -> (i32, i32, i32)| {
    let mut out = [PaletteId::AIR; CELLS];
    for y in 0..16 {
      for z in 0..16 {
        for x in 0..16 {
          let (a, b, c) = f(x, y, z);
          out[idx(a, b, c)] = s[idx(x, y, z)];
        }
      }
    }
    out
  };
  let t = match r.x {
    90 => step(src, |x, y, z| (x, z, 15 - y)),
    180 => step(src, |x, y, z| (x, 15 - y, 15 - z)),
    270 => step(src, |x, y, z| (x, 15 - z, y)),
    _ => *src,
  };
  match r.y {
    90 => step(&t, |x, y, z| (15 - z, y, x)),
    180 => step(&t, |x, y, z| (15 - x, y, 15 - z)),
    270 => step(&t, |x, y, z| (z, y, 15 - x)),
    _ => t,
  }
}

pub fn material_of(st: &BlockState) -> Mat {
  let n = st.short_name();
  let lit = st.prop("lit").map(|v| v == "true").unwrap_or(false);
  let mut m = Mat {
    roughness: 235,
    emissive: 0,
    transmission: 0,
    metallic: 0,
    fluid: false,
    pbr: None,
    foliage: 0,
  };
  if is_light(n, lit) {
    m.emissive = 255;
    m.roughness = 200;
  }
  if n.contains("glass") || n.ends_with("_pane") {
    m.transmission = 190;
    m.roughness = 40;
  }
  if n.contains("ice") {
    m.transmission = 120;
    m.roughness = 70;
  }
  if matches!(n, "water" | "flowing_water" | "bubble_column") {
    m.transmission = 210;
    m.roughness = 20;
    m.fluid = true;
  }
  if matches!(n, "honey_block" | "slime_block") {
    m.transmission = 150;
    m.roughness = 40;
  }
  if matches!(n, "lava" | "flowing_lava") {
    m.emissive = 255;
  }
  if is_metal(n) {
    m.metallic = 255;
    m.roughness = 70;
  }
  if n.ends_with("_leaves") {
    m.foliage = 1;
  } else if n == "grass_block" {
    m.foliage = 2;
  }
  m
}

fn is_light(n: &str, lit: bool) -> bool {
  const ALWAYS: [&str; 20] = [
    "glowstone",
    "sea_lantern",
    "shroomlight",
    "torch",
    "lantern",
    "campfire",
    "end_rod",
    "beacon",
    "conduit",
    "magma_block",
    "froglight",
    "lava",
    "fire",
    "crying_obsidian",
    "respawn_anchor",
    "jack_o_lantern",
    "amethyst_cluster",
    "glow_lichen",
    "sea_pickle",
    "enchanting_table",
  ];
  if ALWAYS.iter().any(|k| n.contains(k)) {
    return true;
  }
  lit && matches!(n, "redstone_lamp" | "redstone_torch" | "candle")
}

fn is_metal(n: &str) -> bool {
  if n.ends_with("_ore") || n.contains("raw_") {
    return true;
  }
  const WORDS: [&str; 6] = ["iron", "gold", "copper", "netherite", "anvil", "lodestone"];
  if WORDS.iter().any(|k| n.contains(k)) {
    return true;
  }
  matches!(n, "cauldron" | "hopper" | "chain" | "blast_furnace" | "observer" | "piston")
    || n.ends_with("_bars")
}

pub fn tint_of(st: &BlockState) -> Option<[u8; 3]> {
  let n = st.short_name();
  if matches!(n, "water" | "flowing_water" | "bubble_column") {
    return Some([63, 118, 228]);
  }
  if n == "spruce_leaves" {
    return Some([97, 153, 97]);
  }
  if n == "birch_leaves" {
    return Some([128, 167, 85]);
  }
  if n.ends_with("_leaves") || n == "lily_pad" || n == "vine" {
    return Some([119, 171, 47]);
  }
  if n == "grass_block"
    || n == "grass"
    || n == "tall_grass"
    || n == "fern"
    || n == "large_fern"
    || n == "sugar_cane"
    || n.ends_with("_grass")
  {
    return Some([145, 189, 89]);
  }
  None
}
