import package::bindings::{g, grid_descs, inst_bvh, lod_diag};
import package::brickmap::{Grid, sample_brickmap, ts};
import package::common::{CHUNK_INDEX_CAP, CHUNK_SIZE, FLAGS_FLUID, FLAGS_TRANSMISSIVE, INDEX_ENTRY_EMPTY, MAX_LEVEL, NODE_FIXED_WORDS, face_normal_from_index, palette_flags};
import package::trace::{MediumRay, UnifiedHit, make_grid, trace_grid, diag_ray, DIAG_NEAR_CALLS,
  DIAG_LEAF_ITER, DIAG_LEAF_MARCH, DIAG_BVH_NODES, DIAG_FAR_ITERS, DIAG_FAR_TRACES};

fn vol_tint_color(h: WorldHit) -> vec3<f32> {
  if (!h.hit) {
    return vec3<f32>(0.02, 0.02, 0.03);
  }
  var idx = 255u;
  let n = g.grid_count;
  for (var i: u32 = 0u; i < n; i = i + 1u) {
    if (grid_descs[i].palette_base == h.palette_base) {
      idx = i;
      break;
    }
  }

  switch (idx) {
    case 0u: { return vec3<f32>(0.05, 0.80, 0.10); }
    case 1u: { return vec3<f32>(0.90, 0.06, 0.06); }
    case 2u: { return vec3<f32>(0.10, 0.16, 0.90); }
    case 3u: { return vec3<f32>(0.90, 0.85, 0.05); }
    default: { return vec3<f32>(0.20, 0.90, 0.90); }
  }
}

fn degenerate_axis_normal(solid_neg: vec3<f32>, solid_pos: vec3<f32>) -> vec3<f32> {
  let air_pos = vec3<f32>(1.0) - solid_pos;
  let air_neg = vec3<f32>(1.0) - solid_neg;
  let air = air_pos + air_neg;
  if (air.x + air.y + air.z <= 0.0) { return vec3<f32>(0.0, 1.0, 0.0); }
  var axis = 1u;
  if (air.x > air.y && air.x >= air.z) { axis = 0u; }
  else if (air.z > air.y && air.z > air.x) { axis = 2u; }
  var n = vec3<f32>(0.0);
  n[axis] = select(-1.0, 1.0, air_pos[axis] > 0.0);
  return n;
}

fn voxel_normal(g: Grid, voxel: vec3<i32>, face_id: u32, face_n: vec3<f32>) -> vec3<f32> {
  let x = vec3<i32>(1, 0, 0);
  let y = vec3<i32>(0, 1, 0);
  let z = vec3<i32>(0, 0, 1);
  let sn = vec3<f32>(f32(world_solid(g, voxel - x)),
                     f32(world_solid(g, voxel - y)),
                     f32(world_solid(g, voxel - z)));
  let sp = vec3<f32>(f32(world_solid(g, voxel + x)),
                     f32(world_solid(g, voxel + y)),
                     f32(world_solid(g, voxel + z)));
  let d = sn - sp;

  var dw = d;
  if (g.obj_id >= 0) { dw = d.x * g.col0 + d.y * g.col1 + d.z * g.col2; }
  if (dot(dw, dw) > 0.0) { return normalize(dw); }
  let ln = degenerate_axis_normal(sn, sp);
  var lw = ln;
  if (g.obj_id >= 0) { lw = ln.x * g.col0 + ln.y * g.col1 + ln.z * g.col2; }
  return normalize(lw);
}

fn nb_solid_fast(base: u32, leaf: u32, leaf_pal: u32, mask: u64, c: vec3<i32>, off: vec3<i32>) -> f32 {
  let n = c + off;
  if (any(n < vec3<i32>(0)) || any(n > vec3<i32>(3))) { return -1.0; }
  let idx = u32(n.z * 16 + n.y * 4 + n.x);
  if ((mask & (u64(1) << idx)) != u64(0)) {
    let w = ts(leaf + NODE_FIXED_WORDS + (idx >> 1u));
    let v = (w >> ((idx & 1u) * 16u)) & 0xFFFFu;
    return normal_solid(base, v);
  }
  return normal_solid(base, leaf_pal);
}

fn nb_solid_mono(base: u32, color: u32, mask: u64, c: vec3<i32>, off: vec3<i32>) -> f32 {
  let n = c + off;
  if (any(n < vec3<i32>(0)) || any(n > vec3<i32>(3))) { return -1.0; }
  let idx = u32(n.z * 16 + n.y * 4 + n.x);
  if ((mask & (u64(1) << idx)) != u64(0)) { return normal_solid(base, color); }
  return 0.0;
}

fn leaf_brick_of(g: Grid, voxel: vec3<i32>) -> u32 {
  let m = ((voxel % vec3<i32>(i32(CHUNK_SIZE))) + vec3<i32>(i32(CHUNK_SIZE))) % vec3<i32>(i32(CHUNK_SIZE));
  let chunk_i = (voxel - m) / vec3<i32>(i32(CHUNK_SIZE));
  let origin = g.index_origin;
  let dims = g.index_dims;
  let rel = chunk_i - origin;
  if (any(rel < vec3<i32>(0))) { return 0u; }
  if (any(vec3<u32>(rel) >= dims)) { return 0u; }
  let rel_u = vec3<u32>(rel);
  let index_addr = g.tree_base + rel_u.x + rel_u.y * CHUNK_INDEX_CAP
    + rel_u.z * (CHUNK_INDEX_CAP * CHUNK_INDEX_CAP);
  let entry = ts(index_addr);
  if (entry == 0u || entry == INDEX_ENTRY_EMPTY) { return 0u; }
  let chunk_base = g.tree_base + entry - 1u;
  let local = vec3<u32>(m);
  var node_addr = chunk_base;
  for (var level = 0u; level < MAX_LEVEL; level = level + 1u) {
    let mask_lo = ts(node_addr);
    let mask_hi = ts(node_addr + 1u);
    let shift = 8u - (level + 1u) * 2u;
    let cx = (local.x >> shift) & 3u;
    let cy = (local.y >> shift) & 3u;
    let cz = (local.z >> shift) & 3u;
    let child_idx = cz * 16u + cy * 4u + cx;
    var mask_word: u32 = mask_lo;
    var bit_in_word: u32 = child_idx;
    if (child_idx >= 32u) {
      mask_word = mask_hi;
      bit_in_word = child_idx - 32u;
    }
    if ((mask_word & (1u << bit_in_word)) == 0u) { return 0u; }
    if (level == 3u) { return node_addr; }
    var popcount_below: u32;
    if (child_idx < 32u) {
      popcount_below = countOneBits(mask_lo & ((1u << bit_in_word) - 1u));
    } else {
      popcount_below = countOneBits(mask_lo) + countOneBits(mask_hi & ((1u << bit_in_word) - 1u));
    }
    let off = ts(node_addr + NODE_FIXED_WORDS + popcount_below);
    if (off == 0u) { return 0u; }
    node_addr = chunk_base + off;
  }
  return 0u;
}

fn voxel_normal_fast(g: Grid, voxel: vec3<i32>, face_id: u32, face_n: vec3<f32>) -> vec3<f32> {
  let leaf = leaf_brick_of(g, voxel);
  if (leaf == 0u) { return voxel_normal(g, voxel, face_id, face_n); }
  let mask = (u64(ts(leaf + 1u)) << 32u) | u64(ts(leaf));
  let leaf_pal = ts(leaf + 2u) & 0xFFFFu;
  let m = ((voxel % vec3<i32>(i32(CHUNK_SIZE))) + vec3<i32>(i32(CHUNK_SIZE))) % vec3<i32>(i32(CHUNK_SIZE));
  let c = m & vec3<i32>(3);
  var xp: f32;
  var xm: f32;
  var yp: f32;
  var ym: f32;
  var zp: f32;
  var zm: f32;
  if (leaf_pal == 0xFFFFu) {
    let color = ts(leaf + 2u) >> 16u;
    xp = nb_solid_mono(g.palette_base, color, mask, c, vec3<i32>(1, 0, 0));
    xm = nb_solid_mono(g.palette_base, color, mask, c, vec3<i32>(-1, 0, 0));
    yp = nb_solid_mono(g.palette_base, color, mask, c, vec3<i32>(0, 1, 0));
    ym = nb_solid_mono(g.palette_base, color, mask, c, vec3<i32>(0, -1, 0));
    zp = nb_solid_mono(g.palette_base, color, mask, c, vec3<i32>(0, 0, 1));
    zm = nb_solid_mono(g.palette_base, color, mask, c, vec3<i32>(0, 0, -1));
  } else {
    xp = nb_solid_fast(g.palette_base, leaf, leaf_pal, mask, c, vec3<i32>(1, 0, 0));
    xm = nb_solid_fast(g.palette_base, leaf, leaf_pal, mask, c, vec3<i32>(-1, 0, 0));
    yp = nb_solid_fast(g.palette_base, leaf, leaf_pal, mask, c, vec3<i32>(0, 1, 0));
    ym = nb_solid_fast(g.palette_base, leaf, leaf_pal, mask, c, vec3<i32>(0, -1, 0));
    zp = nb_solid_fast(g.palette_base, leaf, leaf_pal, mask, c, vec3<i32>(0, 0, 1));
    zm = nb_solid_fast(g.palette_base, leaf, leaf_pal, mask, c, vec3<i32>(0, 0, -1));
  }
  if (any(vec3<f32>(xp, yp, zp) < vec3<f32>(0.0)) || any(vec3<f32>(xm, ym, zm) < vec3<f32>(0.0))) {
    return voxel_normal(g, voxel, face_id, face_n);
  }
  let sn = vec3<f32>(xm, ym, zm);
  let sp = vec3<f32>(xp, yp, zp);
  let d = sn - sp;
  var dw = d;
  if (g.obj_id >= 0) { dw = d.x * g.col0 + d.y * g.col1 + d.z * g.col2; }
  if (dot(dw, dw) > 0.0) { return normalize(dw); }
  let ln = degenerate_axis_normal(sn, sp);
  var lw = ln;
  if (g.obj_id >= 0) { lw = ln.x * g.col0 + ln.y * g.col1 + ln.z * g.col2; }
  return normalize(lw);
}

fn voxel_center_world(g: Grid, voxel: vec3<i32>) -> vec3<f32> {
  let vc = (vec3<f32>(voxel) + vec3<f32>(0.5)) * g.scale;
  return g.pos + vc.x * g.col0 + vc.y * g.col1 + vc.z * g.col2;
}

fn voxel_at_point(g: Grid, p: vec3<f32>) -> vec3<i32> {
  let d = p - g.pos;
  let l = vec3<f32>(dot(d, g.col0), dot(d, g.col1), dot(d, g.col2)) / g.scale;
  return vec3<i32>(floor(l));
}

fn surface_offset(g: Grid, n: vec3<f32>, eps: f32) -> f32 {
  return (0.5 / max(max(abs(n.x), abs(n.y)), max(abs(n.z), 1e-3)) + eps) * g.scale;
}

fn face_normal_world(g: Grid, face_id: u32) -> vec3<f32> {
  let nl = face_normal_from_index(face_id);
  return normalize(nl.x * g.col0 + nl.y * g.col1 + nl.z * g.col2);
}

struct SceneHit {
  uh: UnifiedHit,
  palette_base: u32,
  voxel_per_meter: f32,
}

fn coverage_r_of(g: Grid) -> f32 {
  return g.coverage_r;
}

fn level_cap(cov: f32, dir: vec3<f32>) -> f32 {
  return cov / max(length(dir.xz), 1e-4);
}

const BVH_HEADER: u32 = 4u;
const BVH_NODE_WORDS: u32 = 8u;
const BVH_STACK: u32 = 16u;

fn bvh_bits(w: u32) -> f32 {
  return bitcast<f32>(inst_bvh[w]);
}

fn bvh_slab(mn: vec3<f32>, mx: vec3<f32>, origin: vec3<f32>, inv: vec3<f32>) -> vec2<f32> {
  let a = (mn - origin) * inv;
  let b = (mx - origin) * inv;
  return vec2<f32>(
    max(max(min(a.x, b.x), min(a.y, b.y)), min(a.z, b.z)),
    min(min(max(a.x, b.x), max(a.y, b.y)), max(a.z, b.z)));
}

fn bvh_node_slab(idx: u32, origin: vec3<f32>, inv: vec3<f32>) -> vec2<f32> {
  let b = BVH_HEADER + idx * BVH_NODE_WORDS;
  let mn = vec3<f32>(bvh_bits(b), bvh_bits(b + 1u), bvh_bits(b + 2u));
  let mx = vec3<f32>(bvh_bits(b + 4u), bvh_bits(b + 5u), bvh_bits(b + 6u));
  return bvh_slab(mn, mx, origin, inv);
}

fn bvh_leaf(gi: Grid, origin: vec3<f32>, dir: vec3<f32>, t_hi_cap: f32, t_min: f32, depth_cap: u32,
            req: u32, best: ptr<function, SceneHit>, best_t: ptr<function, f32>,
            mc: ptr<function, MediumRay>, gap: ptr<function, f32>, marches: ptr<function, u32>) {
  var t_hi = min(*best_t, t_hi_cap);
  if (gi.coverage_r > 0.0) {
    t_hi = min(t_hi, level_cap(gi.coverage_r, dir));
  }
  if (t_min >= t_hi) {
    return;
  }
  *marches = *marches + 1u;
  let mhi = trace_grid(gi, origin, dir, t_hi, t_min, depth_cap, false, req, mc, gap);
  if (mhi.hit && mhi.t < *best_t) {
    *best_t = mhi.t;
    (*best).uh = mhi;
    (*best).palette_base = gi.palette_base;
    (*best).voxel_per_meter = gi.voxel_per_meter;
  }
}

fn trace_near(origin: vec3<f32>, dir: vec3<f32>, t_cap: f32, t_min: f32, depth_cap: u32,
              req: u32, best: ptr<function, SceneHit>, best_t: ptr<function, f32>,
              mc: ptr<function, MediumRay>, gap: ptr<function, f32>) {
  let sampled = diag_ray(origin, dir);
  var leaf_it: u32 = 0u;
  var marches: u32 = 0u;
  var nodes: u32 = 0u;
  if (inst_bvh[0u] == 0u) {
    return;
  }
  let order_base = inst_bvh[1u];
  let inv = 1.0 / dir;
  var stack: array<u32, BVH_STACK>;
  var sp: u32 = 0u;
  stack[0] = 0u;
  sp = 1u;
  loop {
    if (sp == 0u) {
      break;
    }
    sp = sp - 1u;
    nodes = nodes + 1u;
    let node = stack[sp];
    let base = BVH_HEADER + node * BVH_NODE_WORDS;
    let mn = vec3<f32>(bvh_bits(base), bvh_bits(base + 1u), bvh_bits(base + 2u));
    let mx = vec3<f32>(bvh_bits(base + 4u), bvh_bits(base + 5u), bvh_bits(base + 6u));
    let sl = bvh_slab(mn, mx, origin, inv);
    if (sl.x > sl.y || sl.y < t_min || sl.x > *best_t || sl.x > t_cap) {
      continue;
    }
    let count = inst_bvh[base + 7u];
    if (count == 0u) {
      let left = node + 1u;
      let right = inst_bvh[base + 3u];
      let sl_l = bvh_node_slab(left, origin, inv);
      let sl_r = bvh_node_slab(right, origin, inv);
      let ok_l = sl_l.x <= sl_l.y && sl_l.y >= t_min && sl_l.x <= *best_t && sl_l.x <= t_cap;
      let ok_r = sl_r.x <= sl_r.y && sl_r.y >= t_min && sl_r.x <= *best_t && sl_r.x <= t_cap;
      let l_first = sl_l.x <= sl_r.x;
      let near = select(right, left, l_first);
      let far = select(left, right, l_first);
      let far_ok = select(ok_l, ok_r, l_first);
      let near_ok = select(ok_r, ok_l, l_first);
      if (far_ok && sp + 2u <= BVH_STACK) {
        stack[sp] = far;
        sp = sp + 1u;
      }
      if (near_ok && sp + 1u <= BVH_STACK) {
        stack[sp] = near;
        sp = sp + 1u;
      }
      continue;
    }
    let first = order_base + inst_bvh[base + 3u];
    let tl = max(t_min, sl.x);
    let th = min(t_cap, sl.y);
    leaf_it = leaf_it + count;
    for (var k: u32 = 0u; k < count; k = k + 1u) {
      bvh_leaf(make_grid(inst_bvh[first + k]), origin, dir, th, tl, depth_cap, req,
               best, best_t, mc, gap, &marches);
    }
  }
  if (sampled) {
    atomicAdd(&lod_diag[DIAG_NEAR_CALLS], 1u);
    atomicAdd(&lod_diag[DIAG_LEAF_ITER], leaf_it);
    atomicAdd(&lod_diag[DIAG_LEAF_MARCH], marches);
    atomicAdd(&lod_diag[DIAG_BVH_NODES], nodes);
  }
}

fn trace_far(origin: vec3<f32>, dir: vec3<f32>, t_cap: f32, t_min: f32, depth_cap: u32,
             req: u32, far: u32, origin_rel: vec2<f32>, shell: ptr<function, f32>,
             best: ptr<function, SceneHit>, best_t: ptr<function, f32>,
             mc: ptr<function, MediumRay>, gap: ptr<function, f32>) {
  let far_base = inst_bvh[2u];
  let far_count = inst_bvh[3u];
  let sampled = diag_ray(origin, dir);
  var iters: u32 = 0u;
  var traces: u32 = 0u;
  let a = dot(dir.xz, dir.xz);
  let b = dot(origin_rel, dir.xz);
  let o2 = dot(origin_rel, origin_rel);
  for (var k: u32 = 0u; k < far_count; k = k + 1u) {
    iters = iters + 1u;
    let sh = *shell;
    let inside = o2 < sh * sh;
    if (far == 0u && inside) {
      continue;
    }
    let gi = make_grid(inst_bvh[far_base + k]);
    var t_lo = t_min;
    if (inside) {
      let r = sh;
      let disc = max(b * b - a * (o2 - r * r), 0.0);
      t_lo = max(t_min, (-b + sqrt(disc)) / max(a, 1e-12));
    }
    var t_hi = min(*best_t, t_cap);
    if (gi.coverage_r > 0.0) {
      t_hi = min(t_hi, level_cap(gi.coverage_r, dir));
    }
    if (t_lo >= t_hi) {
      *shell = max(*shell, coverage_r_of(gi));
      continue;
    }
    traces = traces + 1u;
    let mhi = trace_grid(gi, origin, dir, t_hi, t_lo, depth_cap, false, req, mc, gap);
    if (mhi.hit && mhi.t < *best_t) {
      *best_t = mhi.t;
      (*best).uh = mhi;
      (*best).palette_base = gi.palette_base;
      (*best).voxel_per_meter = gi.voxel_per_meter;
    }
    *shell = max(*shell, coverage_r_of(gi));
  }
  if (sampled) {
    atomicAdd(&lod_diag[DIAG_FAR_ITERS], iters);
    atomicAdd(&lod_diag[DIAG_FAR_TRACES], traces);
  }
}

fn trace_scene(g0: Grid, origin: vec3<f32>, dir: vec3<f32>, t_cap: f32, t_min: f32, depth_cap: u32,
               req: u32, far: u32) -> SceneHit {
  var mc_off = MediumRay(false, g0.palette_base, 0u, vec3<f32>(1.0));
  var gap: f32 = 1.0e+30;
  var shell = coverage_r_of(g0);
  let cam_est = (g0.w_mn + g0.w_mx) * 0.5;
  let origin_rel = (origin - cam_est).xz;
  var best_t = 1e+30;
  var g0_cap = t_cap;
  if (g0.coverage_r > 0.0) {
    g0_cap = min(t_cap, level_cap(g0.coverage_r, dir));
  }
  var best = SceneHit(
    trace_grid(g0, origin, dir, g0_cap, t_min, depth_cap, false, req, &mc_off, &gap), 0u,
    g0.voxel_per_meter);
  if (best.uh.hit) {
    best_t = best.uh.t;
    best.palette_base = g0.palette_base;
    best.voxel_per_meter = g0.voxel_per_meter;
  }
  trace_near(origin, dir, t_cap, t_min, depth_cap, req, &best, &best_t, &mc_off, &gap);
  trace_far(origin, dir, t_cap, t_min, depth_cap, req, far, origin_rel, &shell, &best, &best_t,
             &mc_off, &gap);
  return best;
}

fn normal_solid(base: u32, pal: u32) -> f32 {
  if (pal == 0u) { return 0.0; }
  let flags = palette_flags(base, pal);
  return select(1.0, 0.0, (flags & (FLAGS_FLUID | FLAGS_TRANSMISSIVE)) != 0u);
}

fn world_solid(g: Grid, voxel: vec3<i32>) -> bool {
  return normal_solid(g.palette_base, sample_brickmap(g, voxel)) != 0.0;
}

fn camera_solid_pal(origin_voxel: vec3<f32>) -> u32 {
  return sample_brickmap(make_grid(0u), vec3<i32>(floor(origin_voxel)));
}

struct WorldRayQuery {
  t_min: f32,
  depth_cap: u32,

  req: u32,
  far: u32,
}

fn world_cfg_full(t_min: f32, depth_cap: u32) -> WorldRayQuery {
  return WorldRayQuery(t_min, depth_cap, 0u, 0u);
}

fn world_cfg_primary(t_min: f32, depth_cap: u32) -> WorldRayQuery {
  return WorldRayQuery(t_min, depth_cap, 1u, 1u);
}

fn world_cfg_reflect(t_min: f32, depth_cap: u32) -> WorldRayQuery {
  return WorldRayQuery(t_min, depth_cap, 0u, 1u);
}

struct WorldHit {
  hit: bool,
  t: f32,
  point: vec3<f32>,
  pal: u32,
  n: vec3<f32>,
  face_id: u32,
  voxel: vec3<i32>,
  obj_id: i32,
  palette_base: u32,
  voxel_per_meter: f32,
}

fn world_miss() -> WorldHit {
  return WorldHit(
    false, 0.0, vec3<f32>(0.0), 0u, vec3<f32>(0.0), 0u, vec3<i32>(0), -1, 0u, 1.0);
}

fn world_raycast(g0: Grid, origin: vec3<f32>, dir: vec3<f32>, max_t: f32, cfg: WorldRayQuery) -> WorldHit {
  let s = trace_scene(g0, origin, dir, max_t, cfg.t_min, cfg.depth_cap, cfg.req, cfg.far);
  return WorldHit(
    s.uh.hit, s.uh.t, origin + dir * s.uh.t, s.uh.pal, s.uh.n,
    s.uh.face_id, s.uh.voxel, s.uh.obj_id, s.palette_base, s.voxel_per_meter);
}

fn world_trace_medium(g: Grid, origin: vec3<f32>, dir: vec3<f32>, max_t: f32,
                      stop_on_air: bool, tint: ptr<function, vec3<f32>>) -> WorldHit {
  var mc = MediumRay(stop_on_air, g.palette_base, 0u, vec3<f32>(1.0));

  var gap: f32 = 1.0e+30;
  let h = trace_grid(g, origin, dir, max_t, 0.0, 3u, true, 0u, &mc, &gap);
  *tint = *tint * mc.tint;
  return WorldHit(
    h.hit, h.t, origin + dir * h.t, h.pal, h.n,
    h.face_id, h.voxel, h.obj_id, g.palette_base, g.voxel_per_meter);
}

fn medium_one(gi: Grid, origin: vec3<f32>, dir: vec3<f32>, t_cap: f32, t_min: f32,
              stop_on_air: bool, best: ptr<function, WorldHit>, best_t: ptr<function, f32>,
              tint: ptr<function, vec3<f32>>) {
  let t_hi = min(*best_t, t_cap);
  if (t_min >= t_hi) {
    return;
  }
  var mc = MediumRay(stop_on_air, gi.palette_base, 0u, vec3<f32>(1.0));
  var gap: f32 = 1.0e+30;
  let h = trace_grid(gi, origin, dir, t_hi, t_min, 3u, true, 0u, &mc, &gap);
  *tint = *tint * mc.tint;
  if (h.hit && h.t < *best_t) {
    *best_t = h.t;
    *best = WorldHit(
      h.hit, h.t, origin + dir * h.t, h.pal, h.n, h.face_id, h.voxel, h.obj_id, gi.palette_base,
      gi.voxel_per_meter);
  }
}

fn world_trace_water(origin: vec3<f32>, dir: vec3<f32>, max_t: f32, obj_id: i32,
                     tint: ptr<function, vec3<f32>>) -> WorldHit {
  let g = make_grid(u32(obj_id + 1));
  var best = world_miss();
  var best_t = 1.0e+30;
  medium_one(g, origin, dir, max_t, 0.0, false, &best, &best_t, tint);
  return best;
}

fn medium_near(origin: vec3<f32>, dir: vec3<f32>, t_cap: f32, stop_on_air: bool,
               best: ptr<function, WorldHit>, best_t: ptr<function, f32>,
               tint: ptr<function, vec3<f32>>) {
  if (inst_bvh[0u] == 0u) {
    return;
  }
  let order_base = inst_bvh[1u];
  let inv = 1.0 / dir;
  var stack: array<u32, BVH_STACK>;
  var sp: u32 = 0u;
  stack[0] = 0u;
  sp = 1u;
  loop {
    if (sp == 0u) {
      break;
    }
    sp = sp - 1u;
    let node = stack[sp];
    let base = BVH_HEADER + node * BVH_NODE_WORDS;
    let mn = vec3<f32>(bvh_bits(base), bvh_bits(base + 1u), bvh_bits(base + 2u));
    let mx = vec3<f32>(bvh_bits(base + 4u), bvh_bits(base + 5u), bvh_bits(base + 6u));
    let sl = bvh_slab(mn, mx, origin, inv);
    if (sl.x > sl.y || sl.y < 0.0 || sl.x > *best_t || sl.x > t_cap) {
      continue;
    }
    let count = inst_bvh[base + 7u];
    if (count == 0u) {
      let left = node + 1u;
      let right = inst_bvh[base + 3u];
      let sl_l = bvh_node_slab(left, origin, inv);
      let sl_r = bvh_node_slab(right, origin, inv);
      let ok_l = sl_l.x <= sl_l.y && sl_l.y >= 0.0 && sl_l.x <= *best_t && sl_l.x <= t_cap;
      let ok_r = sl_r.x <= sl_r.y && sl_r.y >= 0.0 && sl_r.x <= *best_t && sl_r.x <= t_cap;
      let l_first = sl_l.x <= sl_r.x;
      let near = select(right, left, l_first);
      let far = select(left, right, l_first);
      let far_ok = select(ok_l, ok_r, l_first);
      let near_ok = select(ok_r, ok_l, l_first);
      if (far_ok && sp + 2u <= BVH_STACK) {
        stack[sp] = far;
        sp = sp + 1u;
      }
      if (near_ok && sp + 1u <= BVH_STACK) {
        stack[sp] = near;
        sp = sp + 1u;
      }
      continue;
    }
    let first = order_base + inst_bvh[base + 3u];
    let tl = max(0.0, sl.x);
    let th = min(t_cap, sl.y);
    for (var k: u32 = 0u; k < count; k = k + 1u) {
      medium_one(make_grid(inst_bvh[first + k]), origin, dir, th, tl, stop_on_air,
                 best, best_t, tint);
    }
  }
}

fn world_trace_glass_path(origin: vec3<f32>, dir: vec3<f32>, max_t: f32, stop_on_air: bool,
                          tint: ptr<function, vec3<f32>>) -> WorldHit {
  let g0 = make_grid(0u);
  let cam_est = (g0.w_mn + g0.w_mx) * 0.5;
  let origin_xz = length((origin - cam_est).xz);
  var best = world_miss();
  var best_t = 1e+30;
  var shell = coverage_r_of(g0);
  var g0_cap = max_t;
  if (g0.coverage_r > 0.0) {
    g0_cap = min(max_t, level_cap(g0.coverage_r, dir));
  }
  medium_one(g0, origin, dir, g0_cap, 0.0, stop_on_air, &best, &best_t, tint);
  medium_near(origin, dir, max_t, stop_on_air, &best, &best_t, tint);
  let far_base = inst_bvh[2u];
  let far_count = inst_bvh[3u];
  for (var k: u32 = 0u; k < far_count; k = k + 1u) {
    let gi = make_grid(inst_bvh[far_base + k]);
    var t_lo = 0.0;
    if (origin_xz < shell && abs(dir.y) < 0.5) {
      t_lo = level_cap(shell, dir);
    }
    var t_cap = max_t;
    if (gi.coverage_r > 0.0) {
      t_cap = min(max_t, level_cap(gi.coverage_r, dir));
    }
    medium_one(gi, origin, dir, t_cap, t_lo, stop_on_air, &best, &best_t, tint);
    shell = max(shell, coverage_r_of(gi));
  }
  return best;
}

fn world_trace_glass_grid(g: Grid, origin: vec3<f32>, dir: vec3<f32>, max_t: f32,
                          stop_on_air: bool, tint: ptr<function, vec3<f32>>) -> WorldHit {
  var best = world_miss();
  var best_t = 1e+30;
  medium_one(g, origin, dir, max_t, 0.0, stop_on_air, &best, &best_t, tint);
  return best;
}

fn world_trace_medium_scene(origin: vec3<f32>, dir: vec3<f32>, max_t: f32, include_far: bool,
                            stop_on_air: bool,
                            tint: ptr<function, vec3<f32>>) -> WorldHit {
  let g0 = make_grid(0u);
  let cam_est = (g0.w_mn + g0.w_mx) * 0.5;
  let origin_xz = length((origin - cam_est).xz);
  var best = world_miss();
  var best_t = 1e+30;
  var shell = coverage_r_of(g0);
  medium_one(g0, origin, dir, max_t, 0.0, stop_on_air, &best, &best_t, tint);
  medium_near(origin, dir, max_t, stop_on_air, &best, &best_t, tint);
  let far_base = inst_bvh[2u];
  let far_count = inst_bvh[3u];
  for (var k: u32 = 0u; k < far_count; k = k + 1u) {
    let gi = make_grid(inst_bvh[far_base + k]);
    var t_lo = 0.0;
    if (include_far) {
      if (origin_xz < shell && abs(dir.y) < 0.5) {
        t_lo = level_cap(shell, dir);
      }
    } else if (origin_xz < shell) {
      continue;
    }
    var t_cap = max_t;
    if (gi.coverage_r > 0.0) {
      t_cap = min(max_t, level_cap(gi.coverage_r, dir));
    }
    if (t_lo < t_cap) {
      medium_one(gi, origin, dir, t_cap, t_lo, stop_on_air, &best, &best_t, tint);
    }
    shell = max(shell, coverage_r_of(gi));
  }
  return best;
}
