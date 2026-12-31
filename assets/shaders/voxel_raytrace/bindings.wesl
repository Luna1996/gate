@group(0) @binding(0) var out_base: texture_storage_2d<rgba16float, write>;

@group(7) @binding(10) var<storage, read_write> refl_req: array<vec4<u32>>;
@group(7) @binding(11) var<storage, read_write> refl_meta: array<atomic<u32>>;
@group(7) @binding(12) var<uniform> refl_cfg: vec4<u32>;

@group(7) @binding(0) var out_tex_src: texture_2d<f32>;
@group(7) @binding(1) var<storage, read_write> eye_adapt: array<atomic<u32>>;

@group(7) @binding(20) var out_tex: texture_storage_2d<rgba16float, write>;
@group(7) @binding(21) var out_base_tex: texture_2d<f32>;
@group(7) @binding(22) var<storage, read_write> refl_sum: array<atomic<u32>>;
@group(7) @binding(23) var<storage, read_write> refl_first: array<atomic<u32>>;
@group(7) @binding(24) var<storage, read_write> refl_ray: array<atomic<u32>>;
@group(7) @binding(25) var refl_spec_hit: texture_storage_2d<r32float, write>;

struct PostUniform {
  mode: u32,
  bloom: f32,
  threshold: f32,
  pad: f32,
}
@group(7) @binding(40) var post_src0: texture_2d<f32>;
@group(7) @binding(41) var post_src1: texture_2d<f32>;
@group(7) @binding(42) var post_dst: texture_storage_2d<rgba16float, write>;
@group(7) @binding(43) var post_final: texture_storage_2d<rgba8unorm, write>;
@group(7) @binding(44) var post_samp: sampler;
@group(7) @binding(45) var<uniform> post_u: PostUniform;
@group(7) @binding(46) var post_deco: texture_2d<f32>;
@group(0) @binding(2) var beam_depth: texture_storage_2d<r32float, read_write>;
@group(0) @binding(3) var<storage, read> eye_adapt_ro: array<u32>;
@group(0) @binding(4) var dda_hit: texture_storage_2d<rgba32uint, read_write>;

const BEAM_DIV: u32 = 4u;

const BEAM_BACKOFF: f32 = 4.0;

struct DdaViewUniform {
  view_proj: mat4x4<f32>,
  inv_view_proj: mat4x4<f32>,
  cam_pos_voxel: vec4<f32>,
  lod: vec4<f32>,
  dlss: vec4<f32>,
  wind: vec4<f32>,
}
@group(0) @binding(1) var<uniform> view_u: DdaViewUniform;

@group(1) @binding(0) var<storage, read> b_struct: array<u32>;
@group(1) @binding(1) var<storage, read> b_leaves: array<u64>;
@group(1) @binding(2) var<storage, read> b_palette: array<u32>;

struct Globals {
  index_origin_x: i32,
  index_origin_y: i32,
  index_origin_z: i32,
  index_origin_w: i32,
  index_dims_x: u32,
  index_dims_y: u32,
  index_dims_z: u32,
  index_dims_w: u32,
  tile_count: u32,
  node_words: u32,
  node_free_words: u32,
  brick_slabs: u32,
  brick_free: u32,
  rejected_tiles: u32,
  grid_count: u32,
  _pad1: u32,
  _pad2: u32,
  _pad3: u32,
  _pad4: u32,
}
@group(1) @binding(3) var<uniform> g: Globals;

@group(1) @binding(4) var light_samp: sampler;

struct MaterialAsset {
  albedo_slot: u32,
  roughmetal_slot: u32,
  emissive_slot: u32,
  transmission_slot: u32,
  height_slot: u32,
  albedo_rough: u32,

  emissive_metal: u32,
  transmission_ior: u32,
  tile_m: f32,
  texture_kind: u32,
};

@group(1) @binding(5) var<storage, read> material_assets: array<MaterialAsset>;

@group(1) @binding(6) var pbr_albedo_rough: texture_2d_array<f32>;
@group(1) @binding(7) var pbr_metal: texture_2d_array<f32>;

@group(1) @binding(8) var pbr_samp: sampler;

@group(1) @binding(9) var<storage, read_write> lod_diag: array<atomic<u32>>;

@group(1) @binding(10) var<storage, read_write> lod_req: array<atomic<u32>>;

@group(1) @binding(12) var<storage, read> occ: array<u32>;

@group(1) @binding(13) var<storage, read> b_struct_p1: array<u32>;

@group(1) @binding(14) var mc_albedo: texture_2d_array<f32>;

@group(1) @binding(15) var mc_samp: sampler;

@group(1) @binding(16) var cloud_weather: texture_2d<f32>;

@group(1) @binding(17) var cloud_samp: sampler;

@group(1) @binding(18) var cloud_noise: texture_3d<f32>;

@group(1) @binding(19) var cloud_tex_scene: texture_2d<f32>;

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
}
@group(2) @binding(0) var<storage, read> grid_descs: array<GridDesc>;

@group(2) @binding(1) var<storage, read> inst_bvh: array<u32>;

@group(2) @binding(2) var<storage, read> obj_pose_rev: array<u32>;

struct LightDesc {
  kind_pos_dir: vec4<f32>,
  color_intensity: vec4<f32>,

  shape: vec4<f32>,
}
struct LightGlobals {
  count: u32,

  refl_tier: u32,

  refl_nest: u32,

  refl_reach: u32,

  base_flags: u32,
  ambient: vec4<f32>,
  exposure_pad: vec4<f32>,
}
struct LightPool {
  g: LightGlobals,
  lights: array<LightDesc, 8u>,
  sky_color: vec4<f32>,
}
@group(3) @binding(0) var<uniform> light_u: LightPool;

const BASE_FLAG_SHADOW: u32 = 1u;

const BASE_FLAG_IMPLICIT_NORMAL: u32 = 2u;

const BASE_FLAG_VOL_TINT: u32 = 4u;

const BASE_FLAG_SOFT_SHADOW: u32 = 32u;

struct GiUniform {
  params: vec4<f32>,

  misc: vec4<f32>,

  flags: vec4<f32>,

  seq: vec4<u32>,

  prev_view_proj: mat4x4<f32>,
};
@group(4) @binding(0) var<uniform> gi_u: GiUniform;

struct FogUniform {
  params: vec4<f32>,

  misc: vec4<f32>,

  misc2: vec4<f32>,

  misc3: vec4<f32>,
}
@group(4) @binding(1) var<uniform> fog_u: FogUniform;

@group(4) @binding(3) var fog_a_w: texture_storage_2d<rgba16float, write>;

@group(0) @binding(21) var<uniform> fog_u_blur: FogUniform;

@group(0) @binding(22) var fog_a_r_blur: texture_2d<f32>;
@group(0) @binding(24) var fog_b_r_blur: texture_2d<f32>;

@group(0) @binding(23) var fog_a_w_blur: texture_storage_2d<rgba16float, write>;
@group(0) @binding(25) var fog_b_w_blur: texture_storage_2d<rgba16float, write>;

@group(5) @binding(0) var<storage, read_write> irc: array<atomic<u32>>;
@group(5) @binding(1) var<storage, read_write> irc_key: array<atomic<u32>>;
@group(5) @binding(2) var<storage, read_write> lt_tile: array<atomic<u32>>;
@group(5) @binding(3) var<storage, read_write> lt_tile_key: array<atomic<u32>>;
@group(5) @binding(4) var<storage, read_write> lt_node: array<atomic<u32>>;
@group(5) @binding(5) var<storage, read_write> lt_node_key: array<atomic<u32>>;
@group(5) @binding(6) var<storage, read_write> gi_stats: array<atomic<u32>>;
@group(5) @binding(7) var<storage, read_write> res_prev: array<atomic<u32>>;
@group(5) @binding(8) var<storage, read_write> res_tmp: array<atomic<u32>>;
@group(5) @binding(9) var<storage, read_write> res_cur: array<atomic<u32>>;
@group(5) @binding(10) var<storage, read_write> gi_merge_req: array<atomic<u32>>;
@group(5) @binding(11) var<storage, read_write> lt_event: array<atomic<u32>>;
@group(5) @binding(12) var<storage, read_write> irc_dirty_mark: array<atomic<u32>>;
@group(5) @binding(13) var<storage, read_write> irc_dirty: array<atomic<u32>>;

struct SunPending {
  root: vec4<i32>,
  normal: vec4<f32>,
}
@group(5) @binding(14) var<storage, read_write> sun_pending: array<SunPending>;
@group(5) @binding(15) var<storage, read_write> sun_pending_count: array<atomic<u32>>;

@group(6) @binding(0) var<uniform> fog_u_read: FogUniform;
@group(6) @binding(1) var fog_tex: texture_2d<f32>;

struct CloudUniform {
  prev_view_proj: mat4x4<f32>,
  params: vec4<f32>,
}
@group(7) @binding(50) var<uniform> cloud_u: CloudUniform;
@group(7) @binding(51) var cloud_out: texture_storage_2d<rgba16float, write>;
@group(7) @binding(52) var cloud_hist: texture_2d<f32>;
@group(7) @binding(53) var cloud_hist_samp: sampler;

@group(0) @binding(30) var dda_vis: texture_storage_2d<rgba32uint, read_write>;
@group(0) @binding(31) var dda_nrm: texture_storage_2d<rgba16float, read_write>;
@group(0) @binding(32) var dda_shadow_tex: texture_storage_2d<rgba16float, read_write>;
@group(0) @binding(33) var<storage, read_write> glass_req: array<u32>;
@group(0) @binding(34) var<storage, read_write> glass_meta: array<atomic<u32>>;
@group(0) @binding(35) var dlss_mvec_tex: texture_storage_2d<rg16float, write>;
@group(0) @binding(36) var dlss_depth_tex: texture_storage_2d<r32float, write>;

struct WaterUniform {
  origin: vec4<f32>,
  params: vec4<f32>,
  color: vec4<f32>,
  flags: vec4<f32>,
  pool: vec4<f32>,
  fall: vec4<f32>,
}
@group(0) @binding(37) var<uniform> water_u: WaterUniform;
