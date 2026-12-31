struct Deco {
  pos: vec4<f32>,
  data: vec4<u32>,
};

struct DecoTile {
  grid: u32,
  cx: i32,
  cy: i32,
  cz: i32,
  start: u32,
  count: u32,
  max_size: f32,
  pad1: u32,
  bmin: vec4<f32>,
  bmax: vec4<f32>,
};

struct SunPending {
  root: vec4<i32>,
  normal: vec4<f32>,
};

struct GridDesc {
  pos_scale: vec4<f32>,
  rot0: vec4<f32>,
  rot1: vec4<f32>,
  rot2: vec4<f32>,
  aabb_min: vec4<f32>,
  aabb_max: vec4<f32>,
  tree_base: u32,
  tree_depth: u32,
  chunk_count: u32,
  palette_base: u32,
  index_origin_x: i32,
  index_origin_y: i32,
  index_origin_z: i32,
  _pad0: u32,
  index_dims_x: u32,
  index_dims_y: u32,
  index_dims_z: u32,
  coverage_r: f32,
  voxel_per_meter: f32,
};

struct DecoU {
  view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  cam_time: vec4<f32>,
  screen: vec4<f32>,
  sun: vec4<f32>,
  sun_col: vec4<f32>,
  sky_col: vec4<f32>,
  lod: vec4<f32>,
  planes: array<vec4<f32>, 6>,
  jitter: vec4<f32>,
};

struct GiU {
  params: vec4<f32>,
  misc: vec4<f32>,
  flags: vec4<f32>,
  seq: vec4<u32>,
  prev_view_proj: mat4x4<f32>,
};

struct LightGlobals {
  count: u32,
  refl_tier: u32,
  refl_nest: u32,
  refl_reach: u32,
  base_flags: u32,
  ambient: vec4<f32>,
  exposure_pad: vec4<f32>,
};

struct LightDesc {
  kind_pos_dir: vec4<f32>,
  color_intensity: vec4<f32>,
  shape: vec4<f32>,
};

struct LightPool {
  g: LightGlobals,
  lights: array<LightDesc, 8>,
  sky_color: vec4<f32>,
};

struct IrcCell {
  c: vec3<u32>,
  level: u32,
  face: u32,
  obj: u32,
};

struct IrcAddr {
  v: vec3<i32>,
  obj: u32,
  level: u32,
  spf: f32,
  parent: f32,
};

struct SunVis {
  vis: f32,
  tint: vec3<f32>,
  ok: bool,
};

@group(0) @binding(0) var<uniform> u: DecoU;
@group(0) @binding(1) var<storage, read> decos: array<Deco>;
@group(0) @binding(2) var<storage, read> grids: array<GridDesc>;
@group(0) @binding(3) var dda_vis: texture_2d<u32>;
@group(0) @binding(4) var<storage, read_write> sun_pending: array<SunPending>;
@group(0) @binding(5) var<storage, read> visible: array<u32>;
@group(0) @binding(6) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> visible_out: array<u32>;
@group(0) @binding(8) var<uniform> gi_u: GiU;
@group(0) @binding(9) var<uniform> light_u: LightPool;
@group(0) @binding(10) var<storage, read> irc: array<atomic<u32>>;
@group(0) @binding(11) var<storage, read> irc_key: array<atomic<u32>>;
@group(0) @binding(12) var<storage, read_write> shades: array<vec4<f32>>;
@group(0) @binding(13) var<storage, read> deco_eye: array<u32>;
@group(0) @binding(14) var hdr_scene: texture_2d<f32>;
@group(0) @binding(15) var<storage, read> obj_pose_rev: array<u32>;
@group(0) @binding(16) var<storage, read> tiles: array<DecoTile>;
@group(0) @binding(17) var<storage, read_write> sun_pending_count: array<atomic<u32>>;

const IRC_WORDS: u32 = 17u;
const IRC_BUCKET: u32 = 8u;
const IRC_MAX_LEVEL: u32 = 11u;
const IRC_FALLBACK_LEVELS: u32 = 4u;
const IRC_LOD_BLEND: f32 = 0.2;
const IRC_W_MIN: f32 = 0.04;
const IRC_NONE: u32 = 0xFFFFFFFFu;
const IRC_K1_VALID: u32 = 0x80000000u;
const IRC_K1_OBJ: u32 = 0x20000000u;
const IRC_W_VAL: u32 = 0u;
const IRC_W_META: u32 = 1u;
const IRC_W_SUN: u32 = 14u;
const IRC_W_SUN_TINT: u32 = 16u;
const IRC_META_SUN_SHIFT: u32 = 8u;
const IRC_META_SUN_MASK: u32 = 0xFFFu;
const GI_AMBIENT_OPEN: f32 = 0.3;
const GI_AMBIENT_FLOOR: f32 = 0.001;
const SCATTER_GAIN: f32 = 0.02;
const BASE_FLAG_SHADOW: u32 = 1u;
const BASE_FLAG_SOFT_SHADOW: u32 = 32u;
const BASE_FLAG_IMPLICIT_NORMAL: u32 = 2u;
const VIS_CAM: u32 = 0xFFFFFFFFu;
const DECO_DIELECTRIC: f32 = 0.055;
const DECO_MIN_PX: f32 = 0.45;
const DECO_MAX_CELLS: u32 = 8u;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) @interpolate(flat) color: vec4<f32>,
  @location(1) @interpolate(flat) cell0: vec4<f32>,
  @location(2) @interpolate(flat) cell1: vec4<f32>,
  @location(3) @interpolate(flat) cell2: vec4<f32>,
  @location(4) @interpolate(flat) cell3: vec4<f32>,
  @location(5) @interpolate(flat) cell4: vec4<f32>,
  @location(6) @interpolate(flat) cell5: vec4<f32>,
  @location(7) @interpolate(flat) cell6: vec4<f32>,
  @location(8) @interpolate(flat) cell7: vec4<f32>,
  @location(9) @interpolate(flat) dist0: vec4<f32>,
  @location(10) @interpolate(flat) dist1: vec4<f32>,
  @location(11) @interpolate(flat) radius: f32,
  @location(12) @interpolate(flat) n_cells: u32,
  @location(13) @interpolate(flat) depth_bias: f32,
};

struct FSOut {
  @location(0) color: vec4<f32>,
  @builtin(frag_depth) depth: f32,
};

fn hash_u32(x: u32) -> u32 {
  var h = x;
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  h = (h ^ (h >> 16u)) * 0x45d9f3bu;
  return h ^ (h >> 16u);
}

fn hash1(x: u32) -> f32 {
  return f32(hash_u32(x) & 0xFFFFu) / 65535.0;
}

fn srgb_channel_to_linear(c: f32) -> f32 {
  if (c <= 0.04045) {
    return c / 12.92;
  }
  return pow((c + 0.055) / 1.055, 2.4);
}

fn decode_rgb(c: u32) -> vec3<f32> {
  let v = vec3<f32>(f32(c & 255u), f32((c >> 8u) & 255u), f32((c >> 16u) & 255u)) / 255.0;
  return vec3<f32>(
    srgb_channel_to_linear(v.x),
    srgb_channel_to_linear(v.y),
    srgb_channel_to_linear(v.z),
  );
}

fn qcomp(w: u32, shift: u32) -> f32 {
  let b = i32((w >> shift) & 255u);
  return f32(select(b, b - 256, b >= 128)) / 127.0;
}

fn dec_dir(d: Deco) -> vec3<f32> {
  return normalize(vec3<f32>(qcomp(d.data.x, 0u), qcomp(d.data.x, 8u), qcomp(d.data.x, 16u)));
}

fn dec_normal(d: Deco) -> vec3<f32> {
  return normalize(vec3<f32>(qcomp(d.data.x, 24u), qcomp(d.data.y, 0u), qcomp(d.data.y, 8u)));
}

fn dec_tag(d: Deco) -> u32 {
  return (d.data.z >> 24u) & 255u;
}

fn dec_rgb(d: Deco) -> u32 {
  return d.data.z & 0xFFFFFFu;
}

fn dec_seg(d: Deco) -> f32 {
  return f32(d.data.y >> 16u) / 256.0;
}

fn dec_vi(d: Deco) -> u32 {
  return d.data.w;
}

fn pos_seed(p: vec3<f32>, vi: u32) -> u32 {
  let h = bitcast<u32>(p.x) ^ (bitcast<u32>(p.y) * 0x9e3779b9u) ^ (bitcast<u32>(p.z) * 0x85ebca6bu) ^ (vi * 0xc2b2ae35u);
  return hash_u32(h);
}

fn sky_rgb() -> vec3<f32> {
  let c = light_u.sky_color.xyz;
  return vec3<f32>(
    srgb_channel_to_linear(c.x),
    srgb_channel_to_linear(c.y),
    srgb_channel_to_linear(c.z),
  );
}

fn sky_luma(c: vec3<f32>) -> f32 {
  return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sky_ambient(dir: vec3<f32>) -> vec3<f32> {
  let c = sky_rgb();
  let luma = sky_luma(c);
  let day = smoothstep(0.0025, 0.12, luma);
  let dusk = smoothstep(0.002, 0.02, luma) * (1.0 - smoothstep(0.05, 0.15, luma));
  let warm = vec3<f32>(1.0, 0.97, 0.92);
  let dusk_col = vec3<f32>(0.35, 0.12, 0.05);
  let hor = mix(mix(c * 1.08, dusk_col, 0.22 * dusk), warm, 0.26 * day * day);
  let zen = mix(c * 0.72, c * vec3<f32>(0.68, 0.76, 0.92), day);
  return mix(hor, zen, smoothstep(-0.03, 0.55, dir.y));
}

fn sky_scatter(dir: vec3<f32>) -> vec3<f32> {
  let s = light_u.g.exposure_pad;
  if (s.z <= 0.0) {
    return vec3<f32>(0.0);
  }
  let l = light_u.lights[0];
  let g = clamp(s.w, -0.95, 0.95);
  let cos_t = dot(dir, l.kind_pos_dir.yzw);
  let d = max(1.0 + g * g - 2.0 * g * cos_t, 1e-3);
  let lobe = (1.0 - g * g) / pow(d, 1.5);
  let horizon = smoothstep(-0.05, 0.22, dir.y);
  let tint = mix(sky_ambient(dir), l.color_intensity.xyz * l.color_intensity.w, 0.35);
  return tint * (s.z * max(lobe - 1.0, 0.0) * horizon * SCATTER_GAIN);
}

fn face_of_normal(n: vec3<f32>) -> u32 {
  let a = abs(n);
  if (a.y >= a.x && a.y >= a.z) {
    return select(2u, 3u, n.y > 0.0);
  }
  if (a.x >= a.z) {
    return select(0u, 1u, n.x > 0.0);
  }
  return select(4u, 5u, n.z > 0.0);
}

fn deco_face_normal(f: u32) -> vec3<f32> {
  if (f == 0u) { return vec3<f32>(1.0, 0.0, 0.0); }
  if (f == 1u) { return vec3<f32>(-1.0, 0.0, 0.0); }
  if (f == 2u) { return vec3<f32>(0.0, 1.0, 0.0); }
  if (f == 3u) { return vec3<f32>(0.0, -1.0, 0.0); }
  if (f == 4u) { return vec3<f32>(0.0, 0.0, 1.0); }
  return vec3<f32>(0.0, 0.0, -1.0);
}

fn gi_mix(x: u32) -> u32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) + h) * 277803737u;
  return (h >> 22u) + h;
}

fn irc_coord_bits(obj: u32) -> vec3<u32> {
  return select(vec3<u32>(14u, 13u, 14u), vec3<u32>(18u), obj == 0u);
}

fn irc_cell_of(v: vec3<i32>, level: u32, face: u32, obj: u32) -> IrcCell {
  let bits = irc_coord_bits(obj);
  let m = vec3<u32>(v) & ((vec3<u32>(1u) << bits) - vec3<u32>(1u));
  return IrcCell(m >> vec3<u32>(level), level, face, obj);
}

fn irc_cell_key(cl: IrcCell) -> vec2<u32> {
  let c = cl.c;
  let tail = (cl.face << 22u) | (cl.level << 25u) | IRC_K1_VALID;
  if (cl.obj == 0u) {
    return vec2<u32>(c.x | ((c.y & 0x3FFFu) << 18u), (c.y >> 14u) | (c.z << 4u) | tail);
  }
  return vec2<u32>(
    c.x | (c.z << 14u) | ((c.y & 0xFu) << 28u),
    (c.y >> 4u) | ((cl.obj & 0x1FFFu) << 9u) | tail | IRC_K1_OBJ,
  );
}

fn irc_slot_count() -> u32 {
  return arrayLength(&irc) / IRC_WORDS;
}

fn irc_bucket_base(k: vec2<u32>) -> u32 {
  let buckets = irc_slot_count() / IRC_BUCKET;
  return (gi_mix(k.x ^ gi_mix(k.y + 0x9E3779B9u)) & (buckets - 1u)) * IRC_BUCKET;
}

fn irc_find(k: vec2<u32>) -> u32 {
  let base = irc_bucket_base(k);
  for (var j = 0u; j < IRC_BUCKET; j = j + 1u) {
    let b = (base + j) * 2u;
    if (atomicLoad(&irc_key[b + 1u]) == k.y && atomicLoad(&irc_key[b]) == k.x) {
      return base + j;
    }
  }
  return IRC_NONE;
}

fn rgb9e5_unpack(p: u32) -> vec3<f32> {
  return vec3<f32>(f32(p & 0x1FFu), f32((p >> 9u) & 0x1FFu), f32((p >> 18u) & 0x1FFu))
    * exp2(f32(p >> 27u) - 24.0);
}

fn irc_tap(k: vec2<u32>) -> vec4<f32> {
  let s = irc_find(k);
  if (s == IRC_NONE) {
    return vec4<f32>(0.0);
  }
  let b = s * IRC_WORDS;
  let conf = f32(atomicLoad(&irc[b + IRC_W_META]) & 0xFFu) * (1.0 / 255.0);
  if (conf <= 0.0) {
    return vec4<f32>(0.0);
  }
  return vec4<f32>(rgb9e5_unpack(atomicLoad(&irc[b + IRC_W_VAL])) * conf, conf);
}

fn irc_plane(v: vec3<i32>, level: u32, face: u32, obj: u32) -> vec4<f32> {
  let own = irc_tap(irc_cell_key(irc_cell_of(v, level, face, obj)));
  if (level == 0u) {
    return own;
  }
  let axis = face >> 1u;
  let a1 = (axis + 1u) % 3u;
  let a2 = (axis + 2u) % 3u;
  let s = i32(1u << level);
  let inv = 1.0 / f32(s);
  let f1 = (f32(v[a1] & (s - 1)) + 0.5) * inv - 0.5;
  let f2 = (f32(v[a2] & (s - 1)) + 0.5) * inv - 0.5;
  let w1 = abs(f1);
  let w2 = abs(f2);
  var d1 = vec3<i32>(0);
  var d2 = vec3<i32>(0);
  d1[a1] = select(-s, s, f1 > 0.0);
  d2[a2] = select(-s, s, f2 > 0.0);
  var acc = own * ((1.0 - w1) * (1.0 - w2));
  if (w1 > 0.02) {
    acc = acc + irc_tap(irc_cell_key(irc_cell_of(v + d1, level, face, obj))) * (w1 * (1.0 - w2));
  }
  if (w2 > 0.02) {
    acc = acc + irc_tap(irc_cell_key(irc_cell_of(v + d2, level, face, obj))) * ((1.0 - w1) * w2);
  }
  if (w1 > 0.02 && w2 > 0.02) {
    acc = acc + irc_tap(irc_cell_key(irc_cell_of(v + d1 + d2, level, face, obj))) * (w1 * w2);
  }
  return acc;
}

fn irc_display(a: IrcAddr, n_in: vec3<f32>) -> vec4<f32> {
  let n = select(n_in, vec3<f32>(0.0, 1.0, 0.0), dot(n_in, n_in) < 1e-6);
  let w = n * n;
  var acc = vec4<f32>(0.0);
  var wsum = 0.0;
  for (var ax = 0u; ax < 3u; ax = ax + 1u) {
    if (w[ax] < IRC_W_MIN) {
      continue;
    }
    let face = ax * 2u + select(0u, 1u, n[ax] > 0.0);
    var r = irc_plane(a.v, a.level, face, a.obj);
    var l = a.level + 1u;
    if (a.parent > 0.0 && r.a > 0.0) {
      r = r * (1.0 - a.parent) + irc_plane(a.v, l, face, a.obj) * a.parent;
      l = l + 1u;
    }
    for (var i = 0u; i < IRC_FALLBACK_LEVELS && r.a < 0.5; i = i + 1u) {
      r = r + irc_plane(a.v, l, face, a.obj) * (1.0 - r.a);
      l = l + 1u;
    }
    acc = acc + r * w[ax];
    wsum = wsum + w[ax];
  }
  if (!(acc.a > 0.0)) {
    return vec4<f32>(0.0);
  }
  return vec4<f32>(acc.rgb / acc.a, acc.a / wsum);
}

fn irc_sun_mean(mask: u32) -> vec2<f32> {
  let lo = mask & 0x55555555u;
  let hi = (mask >> 1u) & 0x55555555u;
  let seen = countOneBits(lo | hi);
  let sum = 2u * countOneBits(hi) + countOneBits(lo) - seen;
  return vec2<f32>(f32(sum) / (2.0 * f32(max(seen, 1u))), f32(seen));
}

fn irc_sun_tint(raw: u32) -> vec3<f32> {
  return select(vec3<f32>(1.0), rgb9e5_unpack(raw), raw != 0u);
}

fn irc_sun_code() -> u32 {
  let l = light_u.lights[0].kind_pos_dir.yzw;
  let r = light_u.lights[0].shape.y;
  let h = gi_mix(
    bitcast<u32>(l.x)
      ^ gi_mix(
        bitcast<u32>(l.y)
          ^ gi_mix(bitcast<u32>(l.z) ^ gi_mix(bitcast<u32>(r) ^ gi_u.seq.z)),
      ),
  );
  return h & IRC_META_SUN_MASK;
}

fn irc_sun_lookup(a: IrcAddr, face: u32) -> SunVis {
  let code = irc_sun_code();
  for (var i = 0u; i < IRC_FALLBACK_LEVELS; i = i + 1u) {
    let s = irc_find(irc_cell_key(irc_cell_of(a.v, a.level + i, face, a.obj)));
    if (s == IRC_NONE) {
      continue;
    }
    let b = s * IRC_WORDS;
    let meta_w = atomicLoad(&irc[b + IRC_W_META]);
    if (((meta_w >> IRC_META_SUN_SHIFT) & IRC_META_SUN_MASK) != code) {
      continue;
    }
    let m = irc_sun_mean(atomicLoad(&irc[b + IRC_W_SUN]));
    if (m.y < 0.5) {
      continue;
    }
    return SunVis(m.x, irc_sun_tint(atomicLoad(&irc[b + IRC_W_SUN_TINT])), true);
  }
  return SunVis(0.0, vec3<f32>(1.0), false);
}

fn deco_addr(root_v: vec3<i32>, obj: u32, root_c: vec3<f32>, sc: f32) -> IrcAddr {
  let dist = length(root_c - u.cam_time.xyz);
  let px = max(dist * u.lod.x, 1e-6);
  let cell_tgt = max(gi_u.params.y, f32(max(u32(gi_u.flags.y), 1u)));
  var foot = px * cell_tgt;
  if (obj != 0u) {
    foot = foot / max(sc, 1e-6);
  }
  let lf = log2(max(foot, 1e-6));
  let level = clamp(u32(ceil(max(lf, 0.0))), 0u, IRC_MAX_LEVEL);
  var parent = 0.0;
  if (level < IRC_MAX_LEVEL) {
    parent = 1.0 - smoothstep(0.0, IRC_LOD_BLEND, f32(level) - lf);
  }
  let cell_px = f32(1u << level) * gi_u.params.y / max(foot, 1e-6);
  let per = cell_px / max(gi_u.flags.y, 1.0);
  return IrcAddr(root_v, obj, level, per * per, parent);
}

fn deco_ambient(n: vec3<f32>, cov: f32) -> vec3<f32> {
  let hemi = 0.5 + 0.5 * max(n.y, 0.0);
  let gap = 1.0 - clamp(cov, 0.0, 1.0);
  let open = GI_AMBIENT_OPEN * hemi * gap * gap * gap * gap;
  return sky_ambient(n) * (open + GI_AMBIENT_FLOOR);
}

fn deco_root_sample(g: GridDesc, gi: u32, root_i: vec3<i32>, root_c: vec3<f32>, margin: f32) -> vec4<f32> {
  let clip = u.view_proj * vec4<f32>(root_c, 1.0);
  if (clip.w <= 1e-6) { return vec4<f32>(0.0); }
  let ndc = clip.xyz / clip.w;
  if (abs(ndc.x) > 1.0 || abs(ndc.y) > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
    return vec4<f32>(0.0);
  }
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let dims = vec2<i32>(textureDimensions(dda_vis));
  let hp = clamp(
    vec2<i32>(floor(uv * vec2<f32>(dims) - u.jitter.xy)),
    vec2<i32>(0),
    dims - vec2<i32>(1),
  );
  let raw = textureLoad(dda_vis, hp, 0);
  if (raw.x == VIS_CAM || (raw.w & 1u) == 0u) { return vec4<f32>(0.0); }
  let salt = deco_pose_salt(gi);
  if (raw.y != deco_key0(g, root_i, salt)
    || ((raw.z ^ deco_key1(g, root_i, 0u, gi, salt)) & ~(7u << 16u)) != 0u) {
    let t_vis = bitcast<f32>(raw.x);
    if (t_vis > 0.0 && distance(root_c, u.cam_time.xyz) > t_vis + margin) {
      return vec4<f32>(0.0, 0.0, 0.0, -1.0);
    }
    return vec4<f32>(0.0);
  }
  let hdims = vec2<i32>(textureDimensions(hdr_scene));
  let hc = clamp(
    vec2<i32>(floor(uv * vec2<f32>(hdims) - u.jitter.xy)),
    vec2<i32>(0),
    hdims - vec2<i32>(1),
  );
  return vec4<f32>(textureLoad(hdr_scene, hc, 0).rgb, 1.0);
}

fn deco_root_light(root_i: vec3<i32>, obj: u32, root_c: vec3<f32>, sc: f32, n: vec3<f32>,
                   n_local: vec3<f32>, sun_dir: vec3<f32>, base: vec3<f32>) -> vec3<f32> {
  if ((light_u.g.base_flags & BASE_FLAG_IMPLICIT_NORMAL) == 0u) {
    return base;
  }
  let sun_c = light_u.lights[0].color_intensity.xyz * light_u.lights[0].color_intensity.w;
  var gi = vec3<f32>(0.0);
  var cov = 0.0;
  if (gi_u.misc.x > 0.5) {
    let a = deco_addr(root_i, obj, root_c, sc);
    let d = irc_display(a, n);
    gi = d.rgb;
    cov = d.a;
  }
  let f0 = 0.04;
  let a = max(235.0 / 255.0, 0.05);
  var col = (base + vec3<f32>(f0)) * (deco_ambient(n, cov) + gi);
  let ndl = max(dot(n, sun_dir), 0.0);
  if (ndl > 0.0) {
    var sun_vis = vec3<f32>(0.0);
    if ((light_u.g.base_flags & BASE_FLAG_SHADOW) == 0u) {
      sun_vis = vec3<f32>(1.0);
    } else if ((light_u.g.base_flags & BASE_FLAG_SOFT_SHADOW) != 0u) {
      let sv = irc_sun_lookup(IrcAddr(root_i, obj, 0u, 0.0, 0.0), face_of_normal(n_local));
      if (sv.ok) {
        sun_vis = sv.vis * sv.tint;
      }
    }
    if (any(sun_vis > vec3<f32>(0.0))) {
      let v = normalize(u.cam_time.xyz - root_c);
      let h = normalize(sun_dir + v);
      let fres = f0 + (1.0 - f0) * pow(clamp(1.0 - dot(h, v), 0.0, 1.0), 5.0);
      let ndh = clamp(dot(n, h), 0.0, 1.0);
      let d = ndh * ndh * (a * a - 1.0) + 1.0;
      let ggx = a * a * a * a / (d * d);
      col = col + sun_c * (base + vec3<f32>(fres * ggx)) * (ndl * sun_vis);
    }
  }
  return col;
}

fn deco_fog(root_c: vec3<f32>) -> vec4<f32> {
  let a = light_u.g.exposure_pad;
  if (a.x <= 0.0) {
    return vec4<f32>(0.0);
  }
  let d = root_c - u.cam_time.xyz;
  let dist = length(d);
  let f = 1.0 - exp(-a.x * max(dist - a.y, 0.0));
  if (f <= 0.0) {
    return vec4<f32>(0.0);
  }
  let dir = d / max(dist, 1e-6);
  return vec4<f32>(sky_ambient(dir) + sky_scatter(dir), clamp(f, 0.0, 1.0));
}

const DECO_CHUNK_SIZE: i32 = 256;
const DECO_KEY_ORG_Q: i32 = 8192;

fn deco_key_org(g: GridDesc) -> vec3<i32> {
  let o = vec3<i32>(g.index_origin_x, g.index_origin_y, g.index_origin_z) * DECO_CHUNK_SIZE;
  let q = vec3<i32>(DECO_KEY_ORG_Q);
  return (o / q) * q;
}

fn deco_pose_salt(gi: u32) -> u32 {
  if (gi == 0u || gi >= arrayLength(&obj_pose_rev)) {
    return 0u;
  }
  return gi_mix(obj_pose_rev[gi] * 0x9E3779B1u + 0x85EBCA77u) & 0xFFFFu;
}

fn deco_key0(g: GridDesc, v: vec3<i32>, salt: u32) -> u32 {
  let q = v - deco_key_org(g);
  return ((u32(q.x + 32768) & 0xFFFFu) | ((u32(q.y + 32768) & 0xFFFFu) << 16u)) ^ salt;
}

fn deco_key1(g: GridDesc, v: vec3<i32>, face: u32, gi: u32, salt: u32) -> u32 {
  let q = v - deco_key_org(g);
  return ((u32(q.z + 32768) & 0xFFFFu)
    | ((face & 7u) << 16u)
    | ((gi & 0x1FFFu) << 19u)) ^ salt;
}

const QUAD_CORNERS: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
  vec2<f32>(0.0, 0.0),
  vec2<f32>(1.0, 0.0),
  vec2<f32>(0.0, 1.0),
  vec2<f32>(1.0, 1.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VOut {
  let d = decos[visible[ii]];
  let flag = QUAD_CORNERS[vi];
  let gi = dec_vi(d);
  let g = grids[gi];
  var col0 = vec3<f32>(1.0, 0.0, 0.0);
  var col1 = vec3<f32>(0.0, 1.0, 0.0);
  var col2 = vec3<f32>(0.0, 0.0, 1.0);
  var gpos = vec3<f32>(0.0);
  var sc = 1.0;
  if (gi != 0u) {
    col0 = g.rot0.xyz;
    col1 = g.rot1.xyz;
    col2 = g.rot2.xyz;
    gpos = g.pos_scale.xyz;
    sc = g.pos_scale.w;
  }
  let lp = d.pos.xyz * sc;
  let base_w = gpos + lp.x * col0 + lp.y * col1 + lp.z * col2;
  let s = d.pos.w * sc;
  let seg_len = dec_seg(d) * sc;
  let t = u.cam_time.w;
  let seed = pos_seed(d.pos.xyz, gi);
  let ph = hash1(seed & 1023u) * 6.2831853;
  let flow = dot(base_w.xz, vec2<f32>(0.80, 0.60)) * 0.18 + t * 4.0;
  let wave = sin(flow) * 0.52
    + sin(flow * 0.47 - t * 1.7) * 0.30
    + sin(flow * 1.37 + t * 0.95) * 0.18;
  let flutter = sin(t * 7.4 + ph) * 0.55 + sin(t * 12.6 + ph * 1.9) * 0.30;
  let gust = clamp(wave * 0.85 + flutter * 0.42, -1.4, 1.4);
  let dir_l = dec_dir(d);
  let dir_w = normalize(col0 * dir_l.x + col1 * dir_l.y + col2 * dir_l.z);
  let to_cam = normalize(u.cam_time.xyz - base_w);
  let proj = dir_w - to_cam * dot(dir_w, to_cam);
  let proj_len = length(proj);
  let vdir = select(vec3<f32>(0.0), proj / max(proj_len, 0.0001), proj_len > 0.04);
  let wdir = normalize(cross(to_cam, vdir) + vec3<f32>(0.0001, 0.0, 0.0));
  let H = seg_len * max(proj_len, 0.04);
  let n_cells = u32(clamp(round(seg_len / max(s, 1e-4)), 1.0, f32(DECO_MAX_CELLS)));
  let R = max(vec2<f32>(u.screen.xy), vec2<f32>(1.0, 1.0));
  var cells = array<vec4<f32>, 8>(
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
    vec4<f32>(0.0),
  );
  var dists = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
  var lo = vec2<f32>(1e+20, 1e+20);
  var hi = vec2<f32>(-1e+20, -1e+20);
  var min_z = 1.0;
  let fwd = u.view_proj[1].y;
  for (var k: u32 = 0u; k < DECO_MAX_CELLS; k = k + 1u) {
    if (k < n_cells) {
      let f = (f32(k) + 0.5) / f32(n_cells);
      let cw = base_w + vdir * (H * f) + wdir * (gust * seg_len * (0.10 + 0.40 * f * f));
      let clip = u.view_proj * vec4<f32>(cw, 1.0);
      let qsz = s * (1.0 - 0.22 * f);
      let ndc_z = clip.z / clip.w;
      if (clip.w > 1e-4 && ndc_z >= 0.0 && ndc_z <= 1.0) {
        let ndc = clip.xy / clip.w;
        let pix = (ndc * vec2<f32>(0.5, -0.5) + vec2<f32>(0.5)) * R;
        let half_px = qsz * abs(fwd) * R.y / (2.0 * clip.w);
        if (half_px > 0.0) {
          cells[k] = vec4<f32>(pix, half_px, ndc_z);
          dists[k] = length(cw - u.cam_time.xyz);
          lo = min(lo, pix - vec2<f32>(half_px));
          hi = max(hi, pix + vec2<f32>(half_px));
          min_z = min(min_z, ndc_z);
        }
      }
    }
  }
  let sh = shades[visible[ii]];
  var o: VOut;
  if (hi.x > lo.x) {
    let p_px = mix(lo, hi, flag);
    let p_ndc = vec2<f32>(p_px.x / R.x * 2.0 - 1.0, 1.0 - p_px.y / R.y * 2.0);
    o.pos = vec4<f32>(p_ndc, min_z, 1.0);
  } else {
    o.pos = vec4<f32>(-2.0, -2.0, 0.0, 1.0);
  }
  o.color = vec4<f32>(sh.xyz, 1.0);
  o.cell0 = cells[0];
  o.cell1 = cells[1];
  o.cell2 = cells[2];
  o.cell3 = cells[3];
  o.cell4 = cells[4];
  o.cell5 = cells[5];
  o.cell6 = cells[6];
  o.cell7 = cells[7];
  o.dist0 = vec4<f32>(dists[0], dists[1], dists[2], dists[3]);
  o.dist1 = vec4<f32>(dists[4], dists[5], dists[6], dists[7]);
  o.radius = 0.35;
  o.n_cells = n_cells;
  let id_h = hash_u32(
    bitcast<u32>(d.pos.x)
      ^ (bitcast<u32>(d.pos.y) * 0x9e3779b9u)
      ^ (bitcast<u32>(d.pos.z) * 0x85ebca6bu)
      ^ gi,
  );
  o.depth_bias = 1.0e-7 + f32(id_h & 0xFFFFFFu) / 16777215.0 * 4.0e-7;
  return o;
}

fn in_cell(c: vec4<f32>, p: vec2<f32>) -> bool {
  return c.z > 0.0 && abs(p.x - c.x) <= c.z && abs(p.y - c.y) <= c.z;
}

@fragment
fn fs_main(i: VOut) -> FSOut {
  let p = i.pos.xy;
  var best_z = 2.0;
  var pick_d = 0.0;
  var hit = false;
  if (in_cell(i.cell0, p)) {
    best_z = i.cell0.w;
    pick_d = i.dist0.x;
    hit = true;
  }
  if (i.n_cells > 1u && in_cell(i.cell1, p) && i.cell1.w < best_z) {
    best_z = i.cell1.w;
    pick_d = i.dist0.y;
    hit = true;
  }
  if (i.n_cells > 2u && in_cell(i.cell2, p) && i.cell2.w < best_z) {
    best_z = i.cell2.w;
    pick_d = i.dist0.z;
    hit = true;
  }
  if (i.n_cells > 3u && in_cell(i.cell3, p) && i.cell3.w < best_z) {
    best_z = i.cell3.w;
    pick_d = i.dist0.w;
    hit = true;
  }
  if (i.n_cells > 4u && in_cell(i.cell4, p) && i.cell4.w < best_z) {
    best_z = i.cell4.w;
    pick_d = i.dist1.x;
    hit = true;
  }
  if (i.n_cells > 5u && in_cell(i.cell5, p) && i.cell5.w < best_z) {
    best_z = i.cell5.w;
    pick_d = i.dist1.y;
    hit = true;
  }
  if (i.n_cells > 6u && in_cell(i.cell6, p) && i.cell6.w < best_z) {
    best_z = i.cell6.w;
    pick_d = i.dist1.z;
    hit = true;
  }
  if (i.n_cells > 7u && in_cell(i.cell7, p) && i.cell7.w < best_z) {
    best_z = i.cell7.w;
    pick_d = i.dist1.w;
    hit = true;
  }
  if (!hit) {
    discard;
  }
  let dims = vec2<i32>(textureDimensions(dda_vis));
  let out_sz = max(vec2<i32>(u.screen.xy), vec2<i32>(1, 1));
  let sp = vec2<i32>(
    floor(p * vec2<f32>(dims) / vec2<f32>(out_sz) - u.jitter.xy),
  );
  if (sp.x >= 0 && sp.y >= 0 && sp.x < dims.x && sp.y < dims.y) {
    let raw = textureLoad(dda_vis, sp, 0).x;
    if (raw != 0xFFFFFFFFu) {
      let t_vis = bitcast<f32>(raw);
      if (t_vis > 0.0 && pick_d > t_vis + i.radius + 2.0) {
        discard;
      }
    }
  }
  var o: FSOut;
  o.color = vec4<f32>(i.color.rgb, 1.0);
  o.depth = clamp(best_z + i.depth_bias, 0.0, 1.0);
  return o;
}

fn outside(plane: vec4<f32>, center: vec3<f32>, bound: f32) -> bool {
  return dot(plane.xyz, center) + plane.w < -bound;
}

@compute @workgroup_size(128)
fn cs_cull(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) li: u32,
) {
  if (wid.x == 0u && wid.y == 0u && li == 0u) {
    args[0] = 4u;
  }
  let tile_page = min(u32(u.screen.w), 65535u);
  let tile_idx = wid.y * tile_page + wid.x;
  if (tile_idx >= u32(u.screen.w)) {
    return;
  }
  let tile = tiles[tile_idx];
  let gi = tile.grid;
  let g = grids[gi];
  var col0 = vec3<f32>(1.0, 0.0, 0.0);
  var col1 = vec3<f32>(0.0, 1.0, 0.0);
  var col2 = vec3<f32>(0.0, 0.0, 1.0);
  var gpos = vec3<f32>(0.0);
  var sc = 1.0;
  if (gi != 0u) {
    col0 = g.rot0.xyz;
    col1 = g.rot1.xyz;
    col2 = g.rot2.xyz;
    gpos = g.pos_scale.xyz;
    sc = g.pos_scale.w;
  }
  let tile_mid = (tile.bmin.xyz + tile.bmax.xyz) * 0.5;
  let tile_c = gpos + (tile_mid.x * col0 + tile_mid.y * col1 + tile_mid.z * col2) * sc;
  let tile_bound = length((tile.bmax.xyz - tile.bmin.xyz) * 0.5) * sc;
  if (outside(u.planes[0], tile_c, tile_bound)
    || outside(u.planes[1], tile_c, tile_bound)
    || outside(u.planes[2], tile_c, tile_bound)
    || outside(u.planes[3], tile_c, tile_bound)
    || outside(u.planes[4], tile_c, tile_bound)
    || outside(u.planes[5], tile_c, tile_bound)) {
    return;
  }
  let tile_near = max(distance(u.cam_time.xyz, tile_c) - tile_bound, 0.0);
  let tile_px = tile.max_size * sc * abs(u.view_proj[1].y) * 0.5 * u.screen.y / max(tile_near, 0.001);
  if (tile_px < DECO_MIN_PX) {
    return;
  }
  let total = u32(u.screen.z);
  for (var l = li; l < tile.count; l = l + 128u) {
    let i = tile.start + l;
    if (i >= total) {
      break;
    }
    let pos = decos[i].pos;
    let lp = pos.xyz * sc;
    let center = gpos + lp.x * col0 + lp.y * col1 + lp.z * col2;
    let clip = u.view_proj * vec4<f32>(center, 1.0);
    if (clip.w > 0.0) {
      let px = pos.w * sc * abs(u.view_proj[1].y) * 0.5 * u.screen.y / max(clip.w, 0.001);
      if (px < DECO_MIN_PX) {
        continue;
      }
    }
    let bound = sc * 10.0;
    if (outside(u.planes[0], center, bound)
      || outside(u.planes[1], center, bound)
      || outside(u.planes[2], center, bound)
      || outside(u.planes[3], center, bound)
      || outside(u.planes[4], center, bound)
      || outside(u.planes[5], center, bound)) {
      continue;
    }
    let d = decos[i];
    let face = dec_tag(d);
    let face_n = deco_face_normal(face);
    let root_v = floor(d.pos.xyz - face_n * 0.5);
    let rc = root_v + vec3<f32>(0.5);
    let root_c = gpos + (rc.x * col0 + rc.y * col1 + rc.z * col2) * sc;
    let root_i = vec3<i32>(root_v);
    let face_w = normalize(col0 * face_n.x + col1 * face_n.y + col2 * face_n.z);
    let margin = sc * 4.0;
    var shade = deco_root_sample(g, gi, root_i, root_c + face_w * sc * 0.46, margin);
    if (shade.a < 0.0) {
      continue;
    }
    if (shade.a < 0.5) {
      shade = deco_root_sample(g, gi, root_i, root_c, margin);
    }
    if (shade.a < 0.5) {
      let n_l = dec_normal(d);
      let normal_w = normalize(col0 * n_l.x + col1 * n_l.y + col2 * n_l.z);
      let base = decode_rgb(dec_rgb(d));
      let sun_dir_w = normalize(light_u.lights[0].kind_pos_dir.yzw);
      let soft = (light_u.g.base_flags & (BASE_FLAG_SHADOW | BASE_FLAG_SOFT_SHADOW))
        == (BASE_FLAG_SHADOW | BASE_FLAG_SOFT_SHADOW);
      if (soft && dot(normal_w, sun_dir_w) > 0.0) {
        let sv = irc_sun_lookup(IrcAddr(root_i, gi, 0u, 0.0, 0.0), face_of_normal(n_l));
        if (!sv.ok) {
          let pi = atomicAdd(&sun_pending_count[0], 1u);
          if (pi < arrayLength(&sun_pending)) {
            sun_pending[pi].root = vec4<i32>(root_i, i32(gi) - 1i);
            sun_pending[pi].normal = vec4<f32>(normal_w, 0.0);
          }
        }
      }
      var col = deco_root_light(root_i, gi, root_c, sc, normal_w, n_l, sun_dir_w, base);
      let fog = deco_fog(root_c);
      col = mix(col, fog.rgb, fog.a);
      let exposure = bitcast<f32>(deco_eye[0u]);
      shade = vec4<f32>(col * exposure, 1.0);
    }
    let slot = atomicAdd(&args[1], 1u);
    if (slot < arrayLength(&visible_out)) {
      visible_out[slot] = i;
      shades[i] = shade;
    }
  }
}
