use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use gate_voxel::{ChunkCoord, ChunkSource, ChunkTree, Detail, PaletteEntry, PaletteId};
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
  plans: Mutex<HashMap<String, Option<Arc<BlockPlan>>>>,
  lod: lod::Cell,
  water: Mutex<Option<(PaletteId, i32)>>,
  produced: Mutex<usize>,
}

impl McCity {
  pub fn new(world: Arc<World>, assets: Arc<Assets>, pool: Arc<Pool>, pbr: Arc<PbrMap>) -> Self {
    Self {
      world,
      assets,
      pool,
      pbr,
      plans: Mutex::new(HashMap::new()),
      lod: Arc::new(std::sync::RwLock::new(None)),
      water: Mutex::new(None),
      produced: Mutex::new(0),
    }
  }

  pub fn plan_for(&self, st: &BlockState) -> Option<Arc<BlockPlan>> {
    let key = st.key();
    if let Some(hit) = self.plans.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
      return hit.clone();
    }
    let built = voxel::plan(&self.assets, &self.pool, st, &self.pbr);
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
    match grain {
      1 | 4 => {
        for (i, &pi) in states.iter().enumerate() {
          let Some(plan) = plans.get(pi as usize).and_then(|p| p.clone()) else { continue };
          let org = block_origin(i);
          for f in &plan.fills {
            apply(&mut tree, org, f);
          }
        }
      }
      16 => {
        for (i, &pi) in states.iter().enumerate() {
          let Some(plan) = plans.get(pi as usize).and_then(|p| p.clone()) else { continue };
          if plan.rep.is_air() {
            continue;
          }
          tree.fill_brick(block_origin(i).to_array(), SEC, plan.rep);
        }
      }
      _ => coarse(&mut tree, &states, &plans, grain),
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
  let Fill::Brick { off, extent, id } = f;
  tree.fill_brick((org + IVec3::from(*off)).to_array(), *extent, *id);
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
