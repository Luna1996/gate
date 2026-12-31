#[derive(Debug, Clone, Copy)]
pub struct DecoParams {
  pub density_m2: f32,
  pub length_m: f32,
  pub thickness_m: f32,
  pub spread_m: f32,
}

#[derive(Debug, Clone, Copy)]
pub struct DecoVoxels {
  pub density: f32,
  pub length: f32,
  pub thickness: f32,
  pub spread: f32,
}

impl DecoParams {
  pub const LEAF: Self =
    Self { density_m2: 75.0, length_m: 0.09, thickness_m: 0.125, spread_m: 0.04 };
  pub const GRASS: Self =
    Self { density_m2: 750.0, length_m: 0.10, thickness_m: 0.016, spread_m: 0.035 };

  pub fn of_foliage(kind: u8) -> Self {
    if kind == 1 { Self::LEAF } else { Self::GRASS }
  }

  pub fn in_voxels(self, voxel_per_meter: f32) -> DecoVoxels {
    let vpm = voxel_per_meter.max(1e-6);
    DecoVoxels {
      density: self.density_m2 / (vpm * vpm),
      length: self.length_m * vpm,
      thickness: self.thickness_m * vpm,
      spread: self.spread_m * vpm,
    }
  }
}

impl DecoVoxels {
  pub fn cell_roots(&self, r: u32) -> u32 {
    let d = self.density.max(0.0);
    let whole = d.floor() as u32;
    let frac = ((d - whole as f32) * 256.0).round() as u32;
    whole + u32::from(r < frac)
  }
}

#[derive(Debug, Clone, Copy)]
pub struct Decoration {
  pub face: u8,
  pub pos: [f32; 3],
  pub dir: [f32; 3],
  pub normal: [f32; 3],
  pub color: [u8; 3],
  pub size: f32,
  pub len: f32,
  pub seed: u32,
}

pub fn next_rev() -> u64 {
  static REV: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
  REV.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}
