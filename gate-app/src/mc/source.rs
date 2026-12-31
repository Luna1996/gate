use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use gate_voxel::{
  ChunkCoord, ChunkSource, ChunkTree, DecoParams, Decoration, Detail, PaletteEntry, PaletteId,
};
use glam::IVec3;

use super::assets::Assets;
use super::lod;
use super::material::Pool;
use super::voxel::{self, BlockPlan, Fill, PbrMap};
use super::world::{self, BlockState, World};
use crate::infinite_cubes::{FAR_GRAIN, FAR_SCALES};

const SEC: i32 = 16;
const FAR_CELLS: i32 = 64;

fn cell_blocks_of(scale: i32) -> i32 {
  FAR_GRAIN * scale / super::VOXELS_PER_BLOCK
}

fn water_fills(y0: i32, level: i32, cell_blocks: i32) -> bool {
  (level - y0) * 2 >= cell_blocks
}

pub struct McCity {
  world: Arc<World>,
  assets: Arc<Assets>,
  pool: Arc<Pool>,
  pbr: Arc<PbrMap>,
  voxel_per_meter: f32,
  plans: PlanCache,
  lod: lod::Cell,
  water: Mutex<Option<(PaletteId, i32)>>,
  produced: Mutex<usize>,
}

type PlanCache = Mutex<HashMap<(String, u32), Option<Arc<BlockPlan>>>>;

impl McCity {
  pub fn new(
    world: Arc<World>,
    assets: Arc<Assets>,
    pool: Arc<Pool>,
    pbr: Arc<PbrMap>,
    voxel_per_meter: f32,
  ) -> Self {
    Self {
      world,
      assets,
      pool,
      pbr,
      voxel_per_meter,
      plans: Mutex::new(HashMap::new()),
      lod: Arc::new(std::sync::RwLock::new(None)),
      water: Mutex::new(None),
      produced: Mutex::new(0),
    }
  }

  pub fn plan_for(&self, st: &BlockState) -> Option<Arc<BlockPlan>> {
    self.plan_for_variant(st, 0)
  }

  fn plan_for_variant(&self, st: &BlockState, variant: u32) -> Option<Arc<BlockPlan>> {
    let key = (st.key(), variant);
    if let Some(hit) = self.plans.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
      return hit.clone();
    }
    let built = voxel::plan(&self.assets, &self.pool, st, &self.pbr, variant);
    self.plans.lock().unwrap_or_else(|e| e.into_inner()).insert(key, built.clone());
    built
  }

  pub fn palette_from(&self, from: usize) -> Vec<(PaletteId, PaletteEntry)> {
    self.pool.log_from(from)
  }

  pub fn water_palette(&self) -> Option<PaletteId> {
    self.water.lock().unwrap_or_else(|e| e.into_inner()).map(|(w, _)| w)
  }

  fn produce_far(&self, coord: ChunkCoord, level: usize) -> Option<ChunkTree> {
    let lod = self.lod()?;
    let scale = *FAR_SCALES.get(level - 1)?;
    let cell_blocks = cell_blocks_of(scale);
    let secs = FAR_CELLS * cell_blocks / SEC;
    let cpsec = SEC / cell_blocks;
    let origin = coord.0 * FAR_CELLS * cell_blocks;
    let water = self.water_palette();
    let mut levels: Vec<Option<i32>> = Vec::new();
    if water.is_some() {
      levels.reserve((FAR_CELLS * FAR_CELLS) as usize);
      for kz in 0..FAR_CELLS {
        for kx in 0..FAR_CELLS {
          levels.push(lod.water_level(
            origin.x + kx * cell_blocks,
            origin.z + kz * cell_blocks,
            cell_blocks,
          ));
        }
      }
    }
    let mut tree = ChunkTree::empty();
    let mut buf = [PaletteId::AIR; 512];
    for sz in 0..secs {
      for sx in 0..secs {
        let wx0 = origin.x + sx * SEC;
        let wz0 = origin.z + sz * SEC;
        for sy in 0..secs {
          let n =
            lod.decode(wx0 / SEC, origin.y / SEC + sy, wz0 / SEC, (level - 1) as u8, &mut buf);
          if n == 0 {
            continue;
          }
          for ly in 0..cpsec {
            let y0 = origin.y + (sy * cpsec + ly) * cell_blocks;
            for lz in 0..cpsec {
              for lx in 0..cpsec {
                let id = buf[(lx + cpsec * (lz + cpsec * ly)) as usize];
                let kx = sx * cpsec + lx;
                let ky = sy * cpsec + ly;
                let kz = sz * cpsec + lz;
                let at = (kx + FAR_CELLS * kz) as usize;
                if id.is_air() {
                  if let Some(w) = water
                    && let Some(l) = levels[at]
                    && water_fills(y0, l, cell_blocks)
                  {
                    tree.fill_brick([kx * FAR_GRAIN, ky * FAR_GRAIN, kz * FAR_GRAIN], FAR_GRAIN, w);
                  }
                  continue;
                }
                if water == Some(id) {
                  match levels[at] {
                    Some(l) => {
                      if water_fills(y0, l, cell_blocks) {
                        tree.fill_brick(
                          [kx * FAR_GRAIN, ky * FAR_GRAIN, kz * FAR_GRAIN],
                          FAR_GRAIN,
                          id,
                        );
                      }
                    }
                    None => {
                      tree.fill_brick(
                        [kx * FAR_GRAIN, ky * FAR_GRAIN, kz * FAR_GRAIN],
                        FAR_GRAIN,
                        id,
                      );
                    }
                  }
                  continue;
                }
                tree.fill_brick([kx * FAR_GRAIN, ky * FAR_GRAIN, kz * FAR_GRAIN], FAR_GRAIN, id);
              }
            }
          }
        }
      }
    }
    (!tree.is_empty()).then_some(tree)
  }

  pub fn lod(&self) -> Option<Arc<lod::View>> {
    self.lod.read().unwrap_or_else(|e| e.into_inner()).clone()
  }

  pub fn install_lod(&self, f: lod::File) {
    let mut view =
      lod::View::new(f, |key| self.plan_for(&BlockState::from_key(key)).map(|p| p.rep));
    let water = view
      .find_rep(|n| n.contains("water"))
      .and_then(|w| view.top_mode(w).map(|(h, lo, hi)| (w, h, lo, hi)));
    *self.water.lock().unwrap_or_else(|e| e.into_inner()) = water.map(|(w, h, _, _)| (w, h));
    bevy::log::info!(
      "LOD 装载：{} 列 {} 节、{} KB、名字 {} 个（{} 个没认领到槽 ⇒ 那些节算空）；远场水面查表；水面 {} block（{}..{}）",
      view.cols(),
      view.sections(),
      view.heap_bytes() / 1024,
      view.names(),
      view.missing(),
      water.map_or(-1, |(_, h, _, _)| h),
      water.map_or(-1, |(_, _, lo, _)| lo),
      water.map_or(-1, |(_, _, _, hi)| hi),
    );
    *self.lod.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(view));
  }

  pub fn build_lod(
    &self,
    path: &Path,
    cancel: &AtomicBool,
    progress: impl Fn(usize, usize) + Sync,
  ) -> Result<lod::BuildStats, String> {
    let (stats, f) = lod::build(&self.world, path, cancel, progress)?;
    self.install_lod(f);
    Ok(stats)
  }
}

impl ChunkSource for McCity {
  fn content_y_range(&self) -> Option<(i32, i32)> {
    Some(super::content_y())
  }

  fn produce(
    &self,
    vol: usize,
    coord: ChunkCoord,
    detail: Detail,
    _scratch: &mut gate_voxel::VolumeGrid,
  ) -> Option<ChunkTree> {
    if vol > 0 {
      return self.produce_far(coord, vol);
    }
    let (cx, sy, cz) = (coord.0.x, coord.0.y, coord.0.z);
    if !(0..world::SECTIONS_PER_CHUNK).contains(&sy) {
      return None;
    }
    let chunk = self.world.chunk(cx, cz)?;
    let sec = chunk.section(sy)?;
    if sec.is_empty_layer() {
      return None;
    }
    let plans: Vec<Option<Arc<BlockPlan>>> = sec.palette.iter().map(|s| self.plan_for(s)).collect();
    if plans.iter().all(Option::is_none) {
      return None;
    }
    let mut states = Vec::new();
    sec.unpack_into(&mut states);

    let grain = detail.grain();
    let mut tree = ChunkTree::empty();
    let mut decos: Vec<Decoration> = Vec::new();
    let mut normal_sampler = NormalSampler {
      world: &self.world,
      city: self,
      section: [cx, sy, cz],
      states: &states,
      plans: &plans,
      cache: HashMap::new(),
    };
    match grain {
      1 | 4 => {
        for (i, &pi) in states.iter().enumerate() {
          let Some(base) = plans.get(pi as usize).and_then(|p| p.clone()) else { continue };
          let org = block_origin(i);
          let b = org / SEC;
          let (gx, gy, gz) = (cx * 16 + b.x, sy * 16 + b.y, cz * 16 + b.z);
          let plan = if base.foliage == 1 {
            let variant = if detail == Detail::FULL && leaf_exposed(i, &states, &plans) {
              voxel::block_seed(gx, gy, gz, 1) % voxel::LEAF_VARIANTS
            } else {
              voxel::LEAF_NO_CARVE
            };
            let Some(p) = self.plan_for_variant(&sec.palette[pi as usize], variant) else {
              continue;
            };
            p
          } else {
            base
          };
          tree.set_block_foliage(i, plan.foliage);
          tree.set_block_solid(i, true);
          for f in &plan.fills {
            apply(&mut tree, org, f);
          }
          if plan.foliage != 0 {
            let seed = voxel::block_seed(gx, gy, gz, plan.foliage);
            let params = DecoParams::of_foliage(plan.foliage).in_voxels(self.voxel_per_meter);
            for (face, d) in BLOCK_FACE_DIRS.iter().enumerate() {
              let nb = IVec3::new(b.x + d[0], b.y + d[1], b.z + d[2]);
              if !solid_at(nb, &plans, &states) {
                let mut normal_at = |local: [i32; 3]| {
                  normal_sampler.normal([
                    gx * 16 + local[0],
                    gy * 16 + local[1],
                    gz * 16 + local[2],
                  ])
                };
                let face_deco = voxel::DecoFace {
                  org: org.to_array(),
                  face,
                  solid: &plan.face_solid[face],
                  colors: &plan.face_colors[face * 768..(face + 1) * 768],
                  seed,
                  base: plan.foliage_rgb,
                };
                voxel::face_decos(&face_deco, &params, &mut normal_at, &mut decos);
              }
            }
          }
        }
      }
      16 => {
        for (i, &pi) in states.iter().enumerate() {
          let Some(plan) = plans.get(pi as usize).and_then(|p| p.clone()) else { continue };
          tree.set_block_foliage(i, plan.foliage);
          if plan.rep.is_air() {
            continue;
          }
          tree.set_block_solid(i, true);
          tree.fill_brick(block_origin(i).to_array(), SEC, plan.rep);
        }
      }
      _ => coarse(&mut tree, &states, &plans, grain),
    }
    if !decos.is_empty() {
      tree.set_decorations(decos);
    }
    let n = {
      let mut g = self.produced.lock().unwrap_or_else(|e| e.into_inner());
      *g += 1;
      *g
    };
    if n == 1 {
      bevy::log::info!(
        "MC 首个 section 产出（chunk {cx},{sy},{cz}）：调色板 {} 槽（溢出回退 {} 次）、区块缓存 {:?}、缺失资产 {} 个",
        self.pool.len(),
        self.pool.overflow_count(),
        self.world.stats(),
        self.assets.missing_names().len(),
      );
    } else if n % 256 == 0 {
      bevy::log::debug!("MC section 累计产出 {n}（chunk {cx},{sy},{cz}）");
    }
    (!tree.is_empty()).then_some(tree)
  }

  fn palette_log(&self, from: usize) -> Vec<(PaletteId, PaletteEntry)> {
    self.palette_from(from)
  }

  fn clone_as_any(self: Arc<Self>) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
    let any: Arc<dyn std::any::Any + Send + Sync> = self;
    Some(any)
  }
}

fn block_origin(i: usize) -> IVec3 {
  IVec3::new((i % 16) as i32, (i / 256) as i32, ((i / 16) % 16) as i32) * SEC
}

fn apply(tree: &mut ChunkTree, org: IVec3, f: &Fill) {
  match f {
    Fill::Brick { off, extent, id } => {
      tree.fill_brick((org + IVec3::from(*off)).to_array(), *extent, *id);
    }
    Fill::Mask { off, inside, id } => {
      tree.set_brick_voxels((org + IVec3::from(*off)).to_array(), *inside, *id);
    }
  }
}

fn coarse(tree: &mut ChunkTree, states: &[u16], plans: &[Option<Arc<BlockPlan>>], grain: i32) {
  let mut reps = [PaletteId::AIR; 4096];
  for (i, &pi) in states.iter().enumerate() {
    reps[i] = plans.get(pi as usize).and_then(|p| p.as_ref()).map_or(PaletteId::AIR, |p| p.rep);
  }
  if grain >= 256 {
    if let Some(id) = group_rep(&reps) {
      tree.fill_brick([0, 0, 0], 256, id);
    }
    return;
  }
  let n = 16 / 4;
  let mut buf = [PaletteId::AIR; 64];
  for by in 0..n {
    for bz in 0..n {
      for bx in 0..n {
        for z in 0..4 {
          for y in 0..4 {
            for x in 0..4 {
              let src = ((by * 4 + y) * 256 + (bz * 4 + z) * 16 + (bx * 4 + x)) as usize;
              buf[(z * 16 + y * 4 + x) as usize] = reps[src];
            }
          }
        }
        if let Some(id) = group_rep(&buf) {
          tree.fill_brick([bx * 64, by * 64, bz * 64], 64, id);
        }
      }
    }
  }
}

fn group_rep(buf: &[PaletteId]) -> Option<PaletteId> {
  let solid = buf.iter().filter(|c| !c.is_air()).count();
  if solid * 2 < buf.len() {
    return None;
  }
  voxel::rep_of(buf)
}

const BLOCK_FACE_DIRS: [[i32; 3]; 6] =
  [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

fn solid_at(b: IVec3, plans: &[Option<Arc<BlockPlan>>], states: &[u16]) -> bool {
  if !(0..16).contains(&b.x) || !(0..16).contains(&b.y) || !(0..16).contains(&b.z) {
    return false;
  }
  let i = (b.y * 256 + b.z * 16 + b.x) as usize;
  plans.get(states[i] as usize).and_then(|p| p.as_deref()).is_some_and(|p| p.occludes)
}

fn leaf_exposed(i: usize, states: &[u16], plans: &[Option<Arc<BlockPlan>>]) -> bool {
  let p = IVec3::new((i % 16) as i32, (i / 256) as i32, ((i / 16) % 16) as i32);
  for d in BLOCK_FACE_DIRS {
    let n = IVec3::new(p.x + d[0], p.y + d[1], p.z + d[2]);
    if !(0..16).contains(&n.x) || !(0..16).contains(&n.y) || !(0..16).contains(&n.z) {
      return true;
    }
    if !solid_at(n, plans, states) {
      return true;
    }
  }
  false
}

struct CachedSection {
  states: Vec<u16>,
  plans: Vec<Option<Arc<BlockPlan>>>,
}

struct NormalSampler<'a> {
  world: &'a World,
  city: &'a McCity,
  section: [i32; 3],
  states: &'a [u16],
  plans: &'a [Option<Arc<BlockPlan>>],
  cache: HashMap<[i32; 3], CachedSection>,
}

fn mask_solid(
  states: &[u16],
  plans: &[Option<Arc<BlockPlan>>],
  local: [i32; 3],
  face: usize,
  bit: usize,
) -> bool {
  let idx = (local[0] + local[2] * 16 + local[1] * 256) as usize;
  let Some(state) = states.get(idx).copied() else { return false };
  let Some(plan) = plans.get(state as usize).and_then(|p| p.as_deref()) else { return false };
  (plan.face_normal_solid[face][bit / 64] >> (bit % 64)) & 1 != 0
}

impl NormalSampler<'_> {
  fn cached(&mut self, key: [i32; 3]) -> Option<&CachedSection> {
    if !self.cache.contains_key(&key) {
      let mut cached = CachedSection { states: Vec::new(), plans: Vec::new() };
      if let Some(chunk) = self.world.chunk(key[0], key[2])
        && let Some(section) = chunk.section(key[1])
        && !section.is_empty_layer()
      {
        let plans: Vec<Option<Arc<BlockPlan>>> =
          section.palette.iter().map(|state| self.city.plan_for(state)).collect();
        let mut states = Vec::new();
        section.unpack_into(&mut states);
        cached = CachedSection { states, plans };
      }
      self.cache.insert(key, cached);
    }
    self.cache.get(&key)
  }

  fn solid(&mut self, p: [i32; 3], root: [i32; 3]) -> bool {
    let pb = [p[0].div_euclid(16), p[1].div_euclid(16), p[2].div_euclid(16)];
    let rb = [root[0].div_euclid(16), root[1].div_euclid(16), root[2].div_euclid(16)];
    if pb == rb {
      return true;
    }
    let axis = if pb[0] != rb[0] {
      0
    } else if pb[1] != rb[1] {
      1
    } else {
      2
    };
    let face = if pb[axis] > rb[axis] { axis * 2 } else { axis * 2 + 1 };
    let (x, y, z) = (p[0].rem_euclid(16), p[1].rem_euclid(16), p[2].rem_euclid(16));
    let (u, v) = match face {
      0 | 1 => (y, z),
      2 | 3 => (x, z),
      _ => (x, y),
    };
    let bit = (v * 16 + u) as usize;
    let sb = [pb[0].div_euclid(16), pb[1].div_euclid(16), pb[2].div_euclid(16)];
    let local = [pb[0] - sb[0] * 16, pb[1] - sb[1] * 16, pb[2] - sb[2] * 16];
    if sb == self.section {
      mask_solid(self.states, self.plans, local, face, bit)
    } else {
      let Some(cached) = self.cached(sb) else { return false };
      mask_solid(&cached.states, &cached.plans, local, face, bit)
    }
  }

  fn normal(&mut self, root: [i32; 3]) -> [f32; 3] {
    voxel::implicit_normal(root, |p, root| self.solid(p, root))
  }
}
