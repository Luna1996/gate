use std::collections::HashMap;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, RwLock};

use rayon::prelude::*;

const SOLID_MIN_PERMILLE: u32 = 16;
use super::world::{self, SECTION_VOLUME, SECTIONS_PER_CHUNK, World};
use gate_voxel::PaletteId;

const MAGIC: &[u8; 8] = b"GATELOD1";
const VERSION: u32 = 3;
pub const CELL: i32 = 16;
pub const FINE_CELL: i32 = 2;
const FINE_PER_AXIS: i32 = CELL / FINE_CELL;
const FINE_TOTAL: usize = (FINE_PER_AXIS * FINE_PER_AXIS * FINE_PER_AXIS) as usize;
const MID_CELL: i32 = 4;
const MID_PER_AXIS: i32 = CELL / MID_CELL;
const MID_TOTAL: usize = (MID_PER_AXIS * MID_PER_AXIS * MID_PER_AXIS) as usize;
const COARSE_CELL: i32 = 8;
const COARSE_PER_AXIS: i32 = CELL / COARSE_CELL;
const COARSE_TOTAL: usize = (COARSE_PER_AXIS * COARSE_PER_AXIS * COARSE_PER_AXIS) as usize;
const FINE_AIR: u16 = u16::MAX;
const PROGRESS_COLS: usize = 4096;

const FORMAT_TAG: u64 = 6;

pub fn stamp(map_dir: &Path) -> u64 {
  let mut h = std::collections::hash_map::DefaultHasher::new();
  FORMAT_TAG.hash(&mut h);
  map_dir.hash(&mut h);
  if let Ok(m) = fs::metadata(map_dir.join("level.dat")) {
    m.len().hash(&mut h);
    if let Ok(t) = m.modified() {
      t.hash(&mut h);
    }
  }
  h.finish()
}

pub fn path_for(world_name: &str) -> PathBuf {
  gate_render::data_dir().join("lod").join(format!("{world_name}.lod"))
}

pub struct File {
  pub stamp: u64,
  pub col_min: (i32, i32),
  pub dims: (i32, i32),
  pub sec_y: i32,
  pub names: Vec<String>,
  mask: Vec<u16>,
  offs: Vec<u32>,
  body: Vec<u8>,
  fine_offs: Vec<u32>,
  fine_body: Vec<u8>,
  mid_offs: Vec<u32>,
  mid_body: Vec<u8>,
  coarse_offs: Vec<u32>,
  coarse_body: Vec<u8>,
}

impl File {
  fn col_off(&self, i: usize) -> usize {
    self.offs[i] as usize
  }

  pub fn heap_bytes(&self) -> usize {
    self.body.len()
      + self.fine_body.len()
      + self.mid_body.len()
      + self.coarse_body.len()
      + self.mask.len() * 2
      + self.offs.len() * 4
      + self.fine_offs.len() * 4
      + self.mid_offs.len() * 4
      + self.coarse_offs.len() * 4
      + self.names.iter().map(|n| n.len() + 24).sum::<usize>()
  }

  pub fn read(path: &Path) -> Result<Self, String> {
    let raw = fs::read(path).map_err(|e| format!("读 {} 失败：{e}", path.display()))?;
    let mut c = Cursor { b: &raw, i: 0 };
    if c.take(8)? != MAGIC.as_slice() {
      return Err("魔数不符".into());
    }
    let version = c.u32()?;
    if version != VERSION {
      return Err(format!("版本 {version} ≠ {VERSION}（布局变了，重新构建）"));
    }
    let stamp = c.u64()?;
    let col_min = (c.i32()?, c.i32()?);
    let dims = (c.i32()?, c.i32()?);
    let sec_y = c.i32()?;
    let name_count = c.u32()? as usize;
    let mut names = Vec::with_capacity(name_count);
    for _ in 0..name_count {
      let n = c.u32()? as usize;
      names
        .push(String::from_utf8(c.take(n)?.to_vec()).map_err(|e| format!("名字不是 UTF-8：{e}"))?);
    }
    if dims.0 <= 0 || dims.1 <= 0 || !(1..=SECTIONS_PER_CHUNK).contains(&sec_y) {
      return Err(format!("范围不合法：{}×{} 列、{sec_y} 节", dims.0, dims.1));
    }
    let cols = dims.0 as usize * dims.1 as usize;
    let mut mask = Vec::with_capacity(cols);
    for _ in 0..cols {
      mask.push(c.u16()?);
    }
    let mut offs = Vec::with_capacity(cols);
    for _ in 0..cols {
      offs.push(c.u32()?);
    }
    let body_len = c.u32()? as usize;
    let body = c.take(body_len)?.to_vec();
    let want: u32 = mask.iter().map(|m| m.count_ones()).sum();
    if body.len() != want as usize * 4 {
      return Err(format!("条目区 {} B ≠ 掩码推出来的 {} B", body.len(), want * 4));
    }
    let mut fine_offs = Vec::with_capacity(want as usize);
    for _ in 0..want {
      fine_offs.push(c.u32()?);
    }
    let fine_len = c.u32()? as usize;
    let fine_body = c.take(fine_len)?.to_vec();
    validate_rle(&fine_offs, &fine_body, FINE_TOTAL, "细格")?;
    let mut mid_offs = Vec::with_capacity(want as usize);
    for _ in 0..want {
      mid_offs.push(c.u32()?);
    }
    let mid_len = c.u32()? as usize;
    let mid_body = c.take(mid_len)?.to_vec();
    validate_rle(&mid_offs, &mid_body, MID_TOTAL, "中格")?;
    let mut coarse_offs = Vec::with_capacity(want as usize);
    for _ in 0..want {
      coarse_offs.push(c.u32()?);
    }
    let coarse_len = c.u32()? as usize;
    let coarse_body = c.take(coarse_len)?.to_vec();
    validate_rle(&coarse_offs, &coarse_body, COARSE_TOTAL, "粗格")?;
    Ok(Self {
      stamp,
      col_min,
      dims,
      sec_y,
      names,
      mask,
      offs,
      body,
      fine_offs,
      fine_body,
      mid_offs,
      mid_body,
      coarse_offs,
      coarse_body,
    })
  }

  pub fn write(&self, path: &Path) -> Result<usize, String> {
    let mut out: Vec<u8> = Vec::with_capacity(self.heap_bytes() + 64);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&self.stamp.to_le_bytes());
    out.extend_from_slice(&self.col_min.0.to_le_bytes());
    out.extend_from_slice(&self.col_min.1.to_le_bytes());
    out.extend_from_slice(&self.dims.0.to_le_bytes());
    out.extend_from_slice(&self.dims.1.to_le_bytes());
    out.extend_from_slice(&self.sec_y.to_le_bytes());
    out.extend_from_slice(&(self.names.len() as u32).to_le_bytes());
    for n in &self.names {
      out.extend_from_slice(&(n.len() as u32).to_le_bytes());
      out.extend_from_slice(n.as_bytes());
    }
    for m in &self.mask {
      out.extend_from_slice(&m.to_le_bytes());
    }
    for o in &self.offs {
      out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(self.body.len() as u32).to_le_bytes());
    out.extend_from_slice(&self.body);
    for o in &self.fine_offs {
      out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(self.fine_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&self.fine_body);
    for o in &self.mid_offs {
      out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(self.mid_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&self.mid_body);
    for o in &self.coarse_offs {
      out.extend_from_slice(&o.to_le_bytes());
    }
    out.extend_from_slice(&(self.coarse_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&self.coarse_body);
    if let Some(dir) = path.parent()
      && let Err(e) = fs::create_dir_all(dir)
    {
      return Err(format!("建目录 {} 失败：{e}", dir.display()));
    }
    fs::write(path, &out).map_err(|e| format!("写 {} 失败：{e}", path.display()))?;
    Ok(out.len())
  }
}

fn validate_rle(offs: &[u32], body: &[u8], total: usize, tag: &str) -> Result<(), String> {
  let mut at = 0usize;
  for (k, &off) in offs.iter().enumerate() {
    if off as usize != at {
      return Err(format!("{tag}偏移 [{k}] = {off} ≠ 走到 {at}（区间不连续）"));
    }
    let mut cells = 0usize;
    while cells < total {
      if at + 3 > body.len() {
        return Err(format!("{tag}区截断"));
      }
      let run = body[at + 2] as usize;
      if run == 0 || cells + run > total {
        return Err(format!("{tag} RLE 长度非法：{run}（已 {cells}/{total}）"));
      }
      cells += run;
      at += 3;
    }
  }
  if at != body.len() {
    return Err(format!("{tag}区多出 {} B（偏移只推到 {at}）", body.len() - at));
  }
  Ok(())
}

struct Cursor<'a> {
  b: &'a [u8],
  i: usize,
}

impl<'a> Cursor<'a> {
  fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
    let end = self.i.checked_add(n).ok_or("长度溢出")?;
    if end > self.b.len() {
      return Err(format!("文件截断：要 {} B，只剩 {} B", n, self.b.len() - self.i));
    }
    let s = &self.b[self.i..end];
    self.i = end;
    Ok(s)
  }
  fn u16(&mut self) -> Result<u16, String> {
    Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("刚好 2 B")))
  }
  fn u32(&mut self) -> Result<u32, String> {
    Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("刚好 4 B")))
  }
  fn u64(&mut self) -> Result<u64, String> {
    Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("刚好 8 B")))
  }
  fn i32(&mut self) -> Result<i32, String> {
    Ok(i32::from_le_bytes(self.take(4)?.try_into().expect("刚好 4 B")))
  }
}

pub struct View {
  f: File,
  rep: Vec<Option<PaletteId>>,
  tops: Vec<i16>,
}

impl View {
  pub fn new(f: File, resolve: impl Fn(&str) -> Option<PaletteId>) -> Self {
    let rep = f.names.iter().map(|n| resolve(n)).collect();
    let tops = vec![-1; (f.dims.0 * f.dims.1) as usize];
    Self { f, rep, tops }
  }

  pub fn heap_bytes(&self) -> usize {
    self.f.heap_bytes()
      + self.rep.len() * std::mem::size_of::<Option<PaletteId>>()
      + self.tops.len() * 2
  }

  pub fn missing(&self) -> usize {
    self.rep.iter().filter(|r| r.is_none()).count()
  }

  pub fn names(&self) -> usize {
    self.f.names.len()
  }

  pub fn cols(&self) -> usize {
    self.f.dims.0 as usize * self.f.dims.1 as usize
  }

  pub fn sections(&self) -> u32 {
    self.f.mask.iter().map(|m| m.count_ones()).sum()
  }

  pub fn find_rep(&self, pred: impl Fn(&str) -> bool) -> Option<PaletteId> {
    self.f.names.iter().position(|n| pred(n)).and_then(|i| self.rep.get(i).copied().flatten())
  }

  pub fn decode(&self, bx: i32, by: i32, bz: i32, level: u8, out: &mut [PaletteId; 512]) -> usize {
    let ix = bx - self.f.col_min.0;
    let iz = bz - self.f.col_min.1;
    if ix < 0
      || iz < 0
      || ix >= self.f.dims.0
      || iz >= self.f.dims.1
      || by < 0
      || by >= self.f.sec_y
    {
      return 0;
    }
    let col = (iz * self.f.dims.0 + ix) as usize;
    let mask = self.f.mask[col];
    if mask & (1u16 << by) == 0 {
      return 0;
    }
    let k = (mask & ((1u16 << by) - 1)).count_ones() as usize;
    let gidx = self.f.col_off(col) / 4 + k;
    let (axis, offsets, body) = match level {
      0 => (FINE_PER_AXIS as usize, &self.f.fine_offs, &self.f.fine_body),
      1 => (MID_PER_AXIS as usize, &self.f.mid_offs, &self.f.mid_body),
      2 => (COARSE_PER_AXIS as usize, &self.f.coarse_offs, &self.f.coarse_body),
      _ => {
        let rep = u16::from_le_bytes([self.f.body[gidx * 4], self.f.body[gidx * 4 + 1]]);
        out[0] = self.map_name(rep);
        return 1;
      }
    };
    let total = axis * axis * axis;
    let Some(&start) = offsets.get(gidx) else { return 0 };
    let mut at = start as usize;
    let mut pos = 0usize;
    while pos < total {
      if at + 3 > body.len() {
        break;
      }
      let name = u16::from_le_bytes([body[at], body[at + 1]]);
      let run = body[at + 2] as usize;
      let id = self.map_name(name);
      let end = (pos + run).min(total);
      out[pos..end].fill(id);
      pos = end;
      at += 3;
    }
    total
  }

  fn map_name(&self, name: u16) -> PaletteId {
    if name == FINE_AIR {
      return PaletteId::AIR;
    }
    self.rep.get(name as usize).copied().flatten().unwrap_or(PaletteId::AIR)
  }

  pub fn top_mode(&mut self, rep: PaletteId) -> Option<(i32, i32, i32)> {
    use rayon::prelude::*;
    let dims = self.f.dims;
    let cols = (dims.0 * dims.1) as usize;
    let tops: Vec<i16> = (0..cols)
      .into_par_iter()
      .map(|col| self.top_height(col, rep).map_or(-1, |h| h as i16))
      .collect();
    let hmax = (self.f.sec_y * CELL) as usize;
    let mut counts = vec![0u32; hmax];
    let mut lo = i32::MAX;
    let mut hi = i32::MIN;
    for &t in &tops {
      if t < 0 {
        continue;
      }
      counts[t as usize] += 1;
      lo = lo.min(t as i32);
      hi = hi.max(t as i32);
    }
    self.tops = tops;
    let mut best = None;
    for (i, &n) in counts.iter().enumerate() {
      if n > 0 && best.is_none_or(|(_, bn)| n > bn) {
        best = Some((i as i32, n));
      }
    }
    best.map(|(h, _)| (h, lo, hi))
  }

  fn water_top_chunk(&self, cx: i32, cz: i32) -> Option<i32> {
    let ix = cx - self.f.col_min.0;
    let iz = cz - self.f.col_min.1;
    if ix < 0 || iz < 0 || ix >= self.f.dims.0 || iz >= self.f.dims.1 {
      return None;
    }
    let v = *self.tops.get((iz * self.f.dims.0 + ix) as usize)?;
    (v >= 0).then_some(v as i32)
  }

  fn water_top_max(&self, bx: i32, bz: i32, cell_blocks: i32) -> Option<i32> {
    let c0x = bx.div_euclid(CELL);
    let c0z = bz.div_euclid(CELL);
    let c1x = (bx + cell_blocks - 1).div_euclid(CELL);
    let c1z = (bz + cell_blocks - 1).div_euclid(CELL);
    let mut best = None;
    for cz in c0z..=c1z {
      for cx in c0x..=c1x {
        if let Some(h) = self.water_top_chunk(cx, cz) {
          best = Some(best.map_or(h, |b: i32| b.max(h)));
        }
      }
    }
    best
  }

  pub fn water_level(&self, bx: i32, bz: i32, cell_blocks: i32) -> Option<i32> {
    let any = self.water_top_max(bx, bz, cell_blocks)?;
    let c0x = bx.div_euclid(CELL) - 1;
    let c0z = bz.div_euclid(CELL) - 1;
    let c1x = (bx + cell_blocks - 1).div_euclid(CELL) + 1;
    let c1z = (bz + cell_blocks - 1).div_euclid(CELL) + 1;
    let mut vals: [i32; 9] = [0; 9];
    let mut n = 0usize;
    for cz in c0z..=c1z {
      for cx in c0x..=c1x {
        if let Some(h) = self.water_top_chunk(cx, cz)
          && n < vals.len()
        {
          vals[n] = h;
          n += 1;
        }
      }
    }
    if n == 0 {
      return Some(any);
    }
    let v = &mut vals[..n];
    v.sort_unstable();
    Some(v[n / 2])
  }

  fn top_height(&self, col: usize, rep: PaletteId) -> Option<i32> {
    let mask = self.f.mask[col];
    if mask == 0 {
      return None;
    }
    let mut k = 0usize;
    let mut cells = [FINE_AIR; FINE_TOTAL];
    for y in (0..self.f.sec_y).rev() {
      if mask & (1 << y) == 0 {
        continue;
      }
      let gidx = self.f.col_off(col) / 4 + k;
      k += 1;
      let Some(&start) = self.f.fine_offs.get(gidx) else { break };
      let mut at = start as usize;
      let mut pos = 0usize;
      while pos < FINE_TOTAL {
        if at + 3 > self.f.fine_body.len() {
          break;
        }
        let name = u16::from_le_bytes([self.f.fine_body[at], self.f.fine_body[at + 1]]);
        let run = self.f.fine_body[at + 2] as usize;
        let end = (pos + run).min(FINE_TOTAL);
        cells[pos..end].fill(name);
        pos = end;
        at += 3;
      }
      for ly in (0..FINE_PER_AXIS).rev() {
        for lz in 0..FINE_PER_AXIS {
          for lx in 0..FINE_PER_AXIS {
            let name =
              cells[(lx + FINE_PER_AXIS * lz + FINE_PER_AXIS * FINE_PER_AXIS * ly) as usize];
            if name == FINE_AIR {
              continue;
            }
            let r = self.rep.get(name as usize).copied().flatten()?;
            return (r == rep).then_some(y * CELL + (ly + 1) * FINE_CELL);
          }
        }
      }
    }
    None
  }
}

#[derive(Debug, Clone, Copy)]
pub struct BuildStats {
  pub cols: usize,
  pub sections: usize,
  pub bytes: usize,
  pub secs: f64,
}

pub fn build(
  world: &World,
  out: &Path,
  cancel: &AtomicBool,
  progress: impl Fn(usize, usize) + Sync,
) -> Result<(BuildStats, File), String> {
  let t0 = std::time::Instant::now();
  let (col_min, dims, regions) = region_bounds(world.dir())?;
  let cols = (dims.0 * dims.1) as usize;
  bevy::log::info!(
    "LOD 构建：{} 个 region、{}×{} 列（chunk {}..{}）→ {}",
    regions,
    dims.0,
    dims.1,
    col_min.0,
    col_min.0 + dims.0,
    out.display()
  );
  let names = Mutex::new(Interner::default());
  let done = AtomicUsize::new(0);
  let per_col: Vec<Option<Vec<SecCol>>> = (0..cols)
    .into_par_iter()
    .map(|i| {
      if cancel.load(Ordering::Relaxed) {
        return None;
      }
      let cx = col_min.0 + (i as i32) % dims.0;
      let cz = col_min.1 + (i as i32) / dims.0;
      let out = column(world, &names, cx, cz);
      let n = done.fetch_add(1, Ordering::Relaxed) + 1;
      if n.is_multiple_of(PROGRESS_COLS) {
        progress(n, cols);
      }
      out
    })
    .collect();
  if cancel.load(Ordering::Relaxed) {
    return Err("已取消".into());
  }
  let names = names.into_inner().unwrap_or_else(|e| e.into_inner());
  let mut mask = Vec::with_capacity(cols);
  let mut offs = Vec::with_capacity(cols);
  let mut body: Vec<u8> = Vec::new();
  let mut fine_offs: Vec<u32> = Vec::new();
  let mut fine_body: Vec<u8> = Vec::new();
  let mut mid_offs: Vec<u32> = Vec::new();
  let mut mid_body: Vec<u8> = Vec::new();
  let mut coarse_offs: Vec<u32> = Vec::new();
  let mut coarse_body: Vec<u8> = Vec::new();
  let mut sections = 0usize;
  for col in &per_col {
    let mut m = 0u16;
    if let Some(items) = col {
      for it in items {
        m |= 1 << it.y;
      }
    }
    mask.push(m);
    offs.push(body.len() as u32);
    if let Some(items) = col {
      for it in items {
        body.extend_from_slice(&it.rep.to_le_bytes());
        body.extend_from_slice(&it.solid.to_le_bytes());
        fine_offs.push(fine_body.len() as u32);
        for &(name, len) in &it.fine {
          fine_body.extend_from_slice(&name.to_le_bytes());
          fine_body.push(len);
        }
        mid_offs.push(mid_body.len() as u32);
        for &(name, len) in &it.mid {
          mid_body.extend_from_slice(&name.to_le_bytes());
          mid_body.push(len);
        }
        coarse_offs.push(coarse_body.len() as u32);
        for &(name, len) in &it.coarse {
          coarse_body.extend_from_slice(&name.to_le_bytes());
          coarse_body.push(len);
        }
        sections += 1;
      }
    }
  }
  let f = File {
    stamp: stamp(world.dir()),
    col_min,
    dims,
    sec_y: SECTIONS_PER_CHUNK,
    names: names.list,
    mask,
    offs,
    body,
    fine_offs,
    fine_body,
    mid_offs,
    mid_body,
    coarse_offs,
    coarse_body,
  };
  let bytes = f.write(out)?;
  let stats = BuildStats { cols, sections, bytes, secs: t0.elapsed().as_secs_f64() };
  Ok((stats, f))
}

type RegionBounds = ((i32, i32), (i32, i32), usize);

fn region_bounds(dir: &Path) -> Result<RegionBounds, String> {
  let rdir = dir.join("region");
  let rd = fs::read_dir(&rdir).map_err(|e| format!("读 {} 失败：{e}", rdir.display()))?;
  let (mut lo, mut hi, mut n) = ((i32::MAX, i32::MAX), (i32::MIN, i32::MIN), 0usize);
  for e in rd.flatten() {
    let name = e.file_name().to_string_lossy().into_owned();
    let Some(t) = name.strip_prefix("r.").and_then(|s| s.strip_suffix(".mca")) else { continue };
    let mut it = t.split('.');
    let (Some(x), Some(z)) = (
      it.next().and_then(|s| s.parse::<i32>().ok()),
      it.next().and_then(|s| s.parse::<i32>().ok()),
    ) else {
      continue;
    };
    lo = (lo.0.min(x), lo.1.min(z));
    hi = (hi.0.max(x), hi.1.max(z));
    n += 1;
  }
  if n == 0 {
    return Err(format!("{} 里没有 r.X.Z.mca", rdir.display()));
  }
  let dims = ((hi.0 - lo.0 + 1) * world::REGION_CHUNKS, (hi.1 - lo.1 + 1) * world::REGION_CHUNKS);
  Ok(((lo.0 * world::REGION_CHUNKS, lo.1 * world::REGION_CHUNKS), dims, n))
}

struct SecCol {
  y: u8,
  rep: u16,
  solid: u16,
  fine: Vec<(u16, u8)>,
  mid: Vec<(u16, u8)>,
  coarse: Vec<(u16, u8)>,
}

fn column(world: &World, names: &Mutex<Interner>, cx: i32, cz: i32) -> Option<Vec<SecCol>> {
  let chunk = world.chunk(cx, cz)?;
  let mut buf: Vec<u16> = Vec::new();
  let mut counts: Vec<u32> = Vec::new();
  let mut out: Vec<SecCol> = Vec::new();
  for y in 0..SECTIONS_PER_CHUNK {
    let Some(sec) = chunk.section(y).filter(|s| !s.is_empty_layer()) else { continue };
    sec.unpack_into(&mut buf);
    let ids: Vec<u16> = {
      let mut g = names.lock().unwrap_or_else(|e| e.into_inner());
      sec
        .palette
        .iter()
        .map(|st| if world::is_air(&st.name) { FINE_AIR } else { g.intern(&st.key()) })
        .collect()
    };
    let fine = fine_cells(&ids, &buf, &mut counts);
    let cells = expand(&fine, FINE_TOTAL);
    let mid_cells = downsample(&cells, FINE_PER_AXIS, MID_PER_AXIS);
    let mid = rle(&mid_cells);
    let coarse_cells = downsample(&mid_cells, MID_PER_AXIS, COARSE_PER_AXIS);
    let coarse = rle(&coarse_cells);
    let full = downsample(&coarse_cells, COARSE_PER_AXIS, 1);
    let rep = full[0];
    let solid = buf
      .iter()
      .filter(|&&pi| sec.palette.get(pi as usize).is_some_and(|st| !world::is_air(&st.name)))
      .count() as u16;
    let fine_any = fine.iter().any(|&(n, _)| n != FINE_AIR);
    if !fine_any && solid as u32 * 1000 < SOLID_MIN_PERMILLE * SECTION_VOLUME as u32 {
      continue;
    }
    out.push(SecCol { y: y as u8, rep, solid, fine, mid, coarse });
  }
  (!out.is_empty()).then_some(out)
}

fn majority(counts: &[u32]) -> Option<(u32, usize)> {
  let mut best: Option<(u32, usize)> = None;
  for (i, &c) in counts.iter().enumerate() {
    if c == 0 {
      continue;
    }
    if best.is_none_or(|(bc, bi)| c > bc || (c == bc && i < bi)) {
      best = Some((c, i));
    }
  }
  best
}

fn fine_cells(ids: &[u16], buf: &[u16], tally: &mut Vec<u32>) -> Vec<(u16, u8)> {
  let pi_at =
    |bx: i32, by: i32, bz: i32| -> usize { buf[(by * 256 + bz * 16 + bx) as usize] as usize };
  let solid_at = |pi: usize| ids.get(pi).is_some_and(|&id| id != FINE_AIR);
  let mut runs: Vec<(u16, u8)> = Vec::with_capacity(32);
  for gy in 0..FINE_PER_AXIS {
    for gz in 0..FINE_PER_AXIS {
      for gx in 0..FINE_PER_AXIS {
        let mut solid = 0u32;
        for y in 0..FINE_CELL {
          for z in 0..FINE_CELL {
            for x in 0..FINE_CELL {
              if solid_at(pi_at(gx * FINE_CELL + x, gy * FINE_CELL + y, gz * FINE_CELL + z)) {
                solid += 1;
              }
            }
          }
        }
        let mut rep = FINE_AIR;
        if solid > 0 {
          let mut top: Option<i32> = None;
          for y in (0..FINE_CELL).rev() {
            let mut n = 0u32;
            for z in 0..FINE_CELL {
              for x in 0..FINE_CELL {
                if solid_at(pi_at(gx * FINE_CELL + x, gy * FINE_CELL + y, gz * FINE_CELL + z)) {
                  n += 1;
                }
              }
            }
            if n * 2 >= (FINE_CELL * FINE_CELL) as u32 {
              top = Some(y);
              break;
            }
          }
          tally.clear();
          tally.resize(ids.len(), 0);
          match top {
            Some(y) => {
              for z in 0..FINE_CELL {
                for x in 0..FINE_CELL {
                  let pi = pi_at(gx * FINE_CELL + x, gy * FINE_CELL + y, gz * FINE_CELL + z);
                  if solid_at(pi) {
                    tally[pi] += 1;
                  }
                }
              }
            }
            None => {
              for y in 0..FINE_CELL {
                for z in 0..FINE_CELL {
                  for x in 0..FINE_CELL {
                    let pi = pi_at(gx * FINE_CELL + x, gy * FINE_CELL + y, gz * FINE_CELL + z);
                    if solid_at(pi) {
                      tally[pi] += 1;
                    }
                  }
                }
              }
            }
          }
          rep = majority(tally).map_or(FINE_AIR, |(_, bi)| ids[bi]);
        }
        match runs.last_mut() {
          Some((n, len)) if *n == rep && *len < u8::MAX => *len += 1,
          _ => runs.push((rep, 1)),
        }
      }
    }
  }
  debug_assert_eq!(runs.iter().map(|&(_, l)| l as usize).sum::<usize>(), FINE_TOTAL);
  runs
}

fn expand(runs: &[(u16, u8)], total: usize) -> Vec<u16> {
  let mut out = Vec::with_capacity(total);
  for &(name, len) in runs {
    for _ in 0..len {
      out.push(name);
    }
  }
  out
}

fn rle(cells: &[u16]) -> Vec<(u16, u8)> {
  let mut runs: Vec<(u16, u8)> = Vec::new();
  for &name in cells {
    match runs.last_mut() {
      Some((n, len)) if *n == name && *len < u8::MAX => *len += 1,
      _ => runs.push((name, 1)),
    }
  }
  runs
}

fn downsample(src: &[u16], src_axis: i32, dst_axis: i32) -> Vec<u16> {
  let sa = src_axis as usize;
  let da = dst_axis as usize;
  let mut out = vec![FINE_AIR; da * da * da];
  for y in 0..da {
    for z in 0..da {
      for x in 0..da {
        let mut vals = [FINE_AIR; 8];
        let mut n = 0usize;
        for dy in 0..2 {
          for dz in 0..2 {
            for dx in 0..2 {
              let v = src[(x * 2 + dx) + sa * ((z * 2 + dz) + sa * (y * 2 + dy))];
              if v != FINE_AIR {
                vals[n] = v;
                n += 1;
              }
            }
          }
        }
        if n == 0 {
          continue;
        }
        let mut best = vals[0];
        let mut bestc = 0usize;
        for i in 0..n {
          let v = vals[i];
          let mut c = 0usize;
          for &w in &vals[..n] {
            if w == v {
              c += 1;
            }
          }
          if c > bestc || (c == bestc && v < best) {
            bestc = c;
            best = v;
          }
        }
        out[x + da * (z + da * y)] = best;
      }
    }
  }
  out
}

#[derive(Default)]
struct Interner {
  map: HashMap<String, u16>,
  list: Vec<String>,
}

impl Interner {
  fn intern(&mut self, key: &str) -> u16 {
    if let Some(&i) = self.map.get(key) {
      return i;
    }
    let i = self.list.len() as u16;
    self.list.push(key.to_string());
    self.map.insert(key.to_string(), i);
    i
  }
}

pub enum Unavailable {
  Missing,
  Bad(String),
  Stale,
}

impl Unavailable {
  pub fn reason(&self, path: &Path) -> String {
    let p = path.display();
    match self {
      Self::Missing => format!("无 {p}"),
      Self::Bad(e) => format!("{p} 不可用：{e}"),
      Self::Stale => format!("{p} 是别的地图 / 存档改过了 → 作废"),
    }
  }
}

pub fn load(path: &Path, want_stamp: u64) -> Result<File, Unavailable> {
  let f = match File::read(path) {
    Ok(f) => f,
    Err(_) if !path.exists() => return Err(Unavailable::Missing),
    Err(e) => return Err(Unavailable::Bad(e)),
  };
  if f.stamp != want_stamp {
    return Err(Unavailable::Stale);
  }
  Ok(f)
}

pub type Cell = std::sync::Arc<RwLock<Option<std::sync::Arc<View>>>>;
