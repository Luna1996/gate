use std::collections::{BTreeMap, BTreeSet};

use bevy::prelude::*;
use gate_render::VoxelScene;
use gate_voxel::{
  CHUNK_SIZE, ChunkCoord, ChunkTree, DecoParams, Decoration, Palette, PaletteFlags, PaletteId,
  VolumeGrid, VoxelCoord,
};
use glam::IVec3;

use super::VOXELS_PER_BLOCK;
use super::voxel::{self, block_seed};

const BLOCK_SEC: i32 = 16;
const BLOCKS_PER_CHUNK: usize = 4096;
const CELLS: usize = 4096;
const BLOCK_FACE_DIRS: [IVec3; 6] = [
  IVec3::new(1, 0, 0),
  IVec3::new(-1, 0, 0),
  IVec3::new(0, 1, 0),
  IVec3::new(0, -1, 0),
  IVec3::new(0, 0, 1),
  IVec3::new(0, 0, -1),
];

#[derive(Resource, Default)]
pub struct DecoSync {
  last_seq: u64,
  cut: BTreeMap<ChunkCoord, BTreeSet<usize>>,
}

fn block_origin(i: usize) -> IVec3 {
  IVec3::new((i % 16) as i32, (i / 256) as i32, ((i / 16) % 16) as i32) * BLOCK_SEC
}

fn block_index(b: IVec3) -> usize {
  (b.x + b.z * 16 + b.y * 256) as usize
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

fn cell_idx(x: i32, y: i32, z: i32) -> usize {
  (y * 256 + z * 16 + x) as usize
}

fn read_block(grid: &VolumeGrid, org: IVec3) -> [PaletteId; CELLS] {
  std::array::from_fn(|i| {
    let x = (i % 16) as i32;
    let z = ((i / 16) % 16) as i32;
    let y = (i / 256) as i32;
    grid.get_voxel(VoxelCoord::from_ivec3(org + IVec3::new(x, y, z))).unwrap_or(PaletteId::AIR)
  })
}

fn scan_block(grid: &VolumeGrid, cells: &[PaletteId; CELLS]) -> (u8, bool) {
  let mut leaves = 0u32;
  let mut grass = 0u32;
  let mut solid = false;
  for id in cells {
    if id.is_air() {
      continue;
    }
    solid = true;
    let foliage = grid.palette().get(*id).foliage;
    if foliage == 1 {
      leaves += 1;
    } else if foliage == 2 {
      grass += 1;
    }
  }
  let kind = if leaves == 0 && grass == 0 {
    0
  } else if leaves >= grass {
    1
  } else {
    2
  };
  (kind, solid)
}

fn face_data(cells: &[PaletteId; CELLS], palette: &Palette) -> ([[u64; 4]; 6], Vec<u8>) {
  let mut masks = [[0u64; 4]; 6];
  let mut reps = [PaletteId::AIR; 64];
  let mut buf = [PaletteId::AIR; 64];
  for bz in 0..4 {
    for by in 0..4 {
      for bx in 0..4 {
        for z in 0..4 {
          for y in 0..4 {
            for x in 0..4 {
              buf[(z * 16 + y * 4 + x) as usize] =
                cells[cell_idx(x + bx * 4, y + by * 4, z + bz * 4)];
            }
          }
        }
        reps[(bx + by * 4 + bz * 16) as usize] = voxel::rep_of(&buf).unwrap_or(PaletteId::AIR);
      }
    }
  }
  let mut colors = vec![0u8; 6 * 256 * 3];
  for (face, mask) in masks.iter_mut().enumerate() {
    for v in 0..16 {
      for u in 0..16 {
        let (x, y, z) = face_coord(face, u, v);
        let bit = (v * 16 + u) as usize;
        if !cells[cell_idx(x, y, z)].is_air() {
          mask[bit / 64] |= 1u64 << (bit % 64);
        }
        let rep = reps[((x / 4) + (y / 4) * 4 + (z / 4) * 16) as usize];
        if rep.is_air() {
          continue;
        }
        let off = (face * 256 + bit) * 3;
        colors[off..off + 3].copy_from_slice(&palette.get(rep).color);
      }
    }
  }
  (masks, colors)
}

fn neighbor_solid(grid: &VolumeGrid, tree: &ChunkTree, cc: ChunkCoord, b: IVec3, d: IVec3) -> bool {
  let nb = b + d;
  if nb.x >= 0 && nb.x < 16 && nb.y >= 0 && nb.y < 16 && nb.z >= 0 && nb.z < 16 {
    return tree.block_solid(block_index(nb));
  }
  let nb_org = cc.0 * CHUNK_SIZE + nb * VOXELS_PER_BLOCK;
  let ncc = ChunkCoord::new(
    nb_org.x.div_euclid(CHUNK_SIZE),
    nb_org.y.div_euclid(CHUNK_SIZE),
    nb_org.z.div_euclid(CHUNK_SIZE),
  );
  let Some(ntree) = grid.chunk(ncc) else { return false };
  let local = (nb_org - ncc.0 * CHUNK_SIZE) / VOXELS_PER_BLOCK;
  ntree.block_solid(block_index(local))
}

struct VoxelFaceCtx<'a> {
  grid: &'a VolumeGrid,
  tree: &'a ChunkTree,
  cc: ChunkCoord,
}

fn add_voxel_faces(
  ctx: &VoxelFaceCtx<'_>,
  b: IVec3,
  local_org: IVec3,
  org: IVec3,
  cells: &[PaletteId; CELLS],
  normal_at: &mut dyn FnMut([i32; 3]) -> [f32; 3],
  out: &mut Vec<Decoration>,
) {
  let grid = ctx.grid;
  let tree = ctx.tree;
  let cc = ctx.cc;
  let palette = grid.palette();
  let vpm = grid.voxel_per_meter();
  for y in 0..16 {
    for z in 0..16 {
      for x in 0..16 {
        let id = cells[cell_idx(x, y, z)];
        if id.is_air() {
          continue;
        }
        let foliage = palette.get(id).foliage;
        if foliage == 0 {
          continue;
        }
        let cell = [x, y, z];
        for (face, d) in BLOCK_FACE_DIRS.iter().enumerate() {
          let nx = x + d.x;
          let ny = y + d.y;
          let nz = z + d.z;
          let exposed = if (0..16).contains(&nx) && (0..16).contains(&ny) && (0..16).contains(&nz) {
            cells[cell_idx(nx, ny, nz)].is_air()
          } else if !neighbor_solid(grid, tree, cc, b, *d) {
            true
          } else {
            let p = org + IVec3::new(nx, ny, nz);
            grid.get_voxel(VoxelCoord::from_ivec3(p)).unwrap_or(PaletteId::AIR).is_air()
          };
          if !exposed {
            continue;
          }
          let params = DecoParams::of_foliage(foliage).in_voxels(vpm);
          voxel::voxel_face_decos(
            local_org.to_array(),
            cell,
            face,
            &params,
            palette.get(id).color,
            normal_at,
            out,
          );
        }
      }
    }
  }
}

fn rebuild_chunk(
  grid: &VolumeGrid,
  cc: ChunkCoord,
  tree: &ChunkTree,
  candidates: &BTreeSet<usize>,
  out: &mut Vec<Decoration>,
) {
  out.clear();
  let vpm = grid.voxel_per_meter();
  let base = cc.0 * CHUNK_SIZE;
  for i in 0..BLOCKS_PER_CHUNK {
    let kind = tree.block_foliage(i);
    if kind == 0 {
      continue;
    }
    let local_org = block_origin(i);
    let org = base + local_org;
    let cells = read_block(grid, org);
    let (masks, colors) = face_data(&cells, grid.palette());
    let b = block_origin(i) / BLOCK_SEC;
    let seed = block_seed(org.x / BLOCK_SEC, org.y / BLOCK_SEC, org.z / BLOCK_SEC, kind);
    let base_color =
      voxel::rep_of(&cells).map(|id| grid.palette().get(id).color).unwrap_or([0, 0, 0]);
    let mut normal_at = |local: [i32; 3]| {
      let root = org + IVec3::new(local[0], local[1], local[2]);
      voxel::implicit_normal(root.to_array(), |p, _| {
        let id = grid
          .get_voxel(VoxelCoord::from_ivec3(IVec3::new(p[0], p[1], p[2])))
          .unwrap_or(PaletteId::AIR);
        !id.is_air()
          && !grid
            .palette()
            .get(id)
            .flags
            .contains(PaletteFlags::FLUID.union(PaletteFlags::TRANSMISSIVE))
      })
    };
    for (face, d) in BLOCK_FACE_DIRS.iter().enumerate() {
      if neighbor_solid(grid, tree, cc, b, *d) {
        continue;
      }
      let colors = &colors[face * 768..(face + 1) * 768];
      let face_deco = voxel::DecoFace {
        org: local_org.to_array(),
        face,
        solid: &masks[face],
        colors,
        seed,
        base: base_color,
      };
      let params = DecoParams::of_foliage(kind).in_voxels(vpm);
      voxel::face_decos(&face_deco, &params, &mut normal_at, out);
    }
    if candidates.contains(&i) {
      add_voxel_faces(
        &VoxelFaceCtx { grid, tree, cc },
        b,
        local_org,
        org,
        &cells,
        &mut normal_at,
        out,
      );
    }
  }
}

pub fn sync_decorations(scene: Option<ResMut<VoxelScene>>, mut state: ResMut<DecoSync>) {
  let Some(mut scene) = scene else { return };
  let grid = scene.volumes.main_mut();
  if grid.is_far_level() {
    return;
  }
  let seq = grid.edit_log_seq();
  let from = if seq < state.last_seq {
    state.cut.clear();
    0
  } else if seq == state.last_seq {
    return;
  } else {
    state.last_seq
  };
  let edits: Vec<(IVec3, IVec3)> = grid.edits_since(from).collect();
  state.last_seq = seq;
  if edits.is_empty() {
    return;
  }

  let mut chunks = BTreeSet::new();
  let mut meta: BTreeMap<ChunkCoord, BTreeSet<usize>> = BTreeMap::new();
  let mut voxel_sets: BTreeMap<ChunkCoord, BTreeSet<usize>> = BTreeMap::new();
  for (lo, hi) in &edits {
    let (lo, hi) = (*lo, *hi);
    let b0 = lo.div_euclid(IVec3::splat(BLOCK_SEC));
    let b1 = (hi - IVec3::ONE).div_euclid(IVec3::splat(BLOCK_SEC));
    for x in b0.x..=b1.x {
      for y in b0.y..=b1.y {
        for z in b0.z..=b1.z {
          let org = IVec3::new(x, y, z) * BLOCK_SEC;
          let cc = ChunkCoord::new(
            org.x.div_euclid(CHUNK_SIZE),
            org.y.div_euclid(CHUNK_SIZE),
            org.z.div_euclid(CHUNK_SIZE),
          );
          if grid.chunk(cc).is_some() {
            let local = (org - cc.0 * CHUNK_SIZE) / BLOCK_SEC;
            meta.entry(cc).or_default().insert(block_index(local));
          }
        }
      }
    }
    let vlo = lo - IVec3::ONE;
    let vhi = hi + IVec3::ONE;
    let vb0 = vlo.div_euclid(IVec3::splat(BLOCK_SEC));
    let vb1 = (vhi - IVec3::ONE).div_euclid(IVec3::splat(BLOCK_SEC));
    for x in vb0.x..=vb1.x {
      for y in vb0.y..=vb1.y {
        for z in vb0.z..=vb1.z {
          let org = IVec3::new(x, y, z) * BLOCK_SEC;
          let cc = ChunkCoord::new(
            org.x.div_euclid(CHUNK_SIZE),
            org.y.div_euclid(CHUNK_SIZE),
            org.z.div_euclid(CHUNK_SIZE),
          );
          if grid.chunk(cc).is_some() {
            let local = (org - cc.0 * CHUNK_SIZE) / BLOCK_SEC;
            voxel_sets.entry(cc).or_default().insert(block_index(local));
          }
        }
      }
    }
    let lo = lo - IVec3::splat(VOXELS_PER_BLOCK);
    let hi = hi + IVec3::splat(VOXELS_PER_BLOCK);
    let c0 = lo.div_euclid(IVec3::splat(CHUNK_SIZE));
    let c1 = (hi - IVec3::ONE).div_euclid(IVec3::splat(CHUNK_SIZE));
    for x in c0.x..=c1.x {
      for y in c0.y..=c1.y {
        for z in c0.z..=c1.z {
          chunks.insert(ChunkCoord::new(x, y, z));
        }
      }
    }
  }

  for (cc, indices) in meta {
    let mut updates = Vec::with_capacity(indices.len());
    for i in indices {
      let org = cc.0 * CHUNK_SIZE + block_origin(i);
      let cells = read_block(grid, org);
      let (kind, solid) = scan_block(grid, &cells);
      updates.push((i, kind, solid));
    }
    if let Some(tree) = grid.chunk_mut(cc) {
      for (i, kind, solid) in updates {
        tree.set_block_foliage(i, kind);
        tree.set_block_solid(i, solid);
      }
    }
  }

  let mut out = Vec::new();
  let empty = BTreeSet::new();
  for (cc, set) in &voxel_sets {
    state.cut.entry(*cc).or_default().extend(set.iter().copied());
  }
  for cc in chunks {
    let Some(tree) = grid.chunk(cc) else { continue };
    let candidates = state.cut.get(&cc).unwrap_or(&empty);
    rebuild_chunk(grid, cc, tree, candidates, &mut out);
    if let Some(tree) = grid.chunk_mut(cc) {
      tree.set_decorations(out.clone());
    }
  }
}
