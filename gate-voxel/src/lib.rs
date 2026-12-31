pub mod chunk_tree;
pub mod coords;
pub mod deco;
pub mod dirty;
pub mod palette;
pub mod produce;
pub mod scene;
pub mod volume;

pub use coords::{
  BRICK_FACTOR, BrickCoord, CHUNK_SIZE, ChunkCoord, LEVEL_EXTENT, MAX_LEVEL, VoxelCoord,
  child_linear_idx,
};

pub use chunk_tree::{
  BrickState, ChunkTree, LEAF_INLINE_WORDS, LEAF_VOXELS_PER_WORD, MONO_LEAF_TAG, NODE_OFFSET_NONE,
  NodeDesc, NodeLayout, NodeView, ROOT_WIRE_WORDS, TreeDirty, leaf_rep_palette, pack_palette_word,
};

pub use deco::{DecoParams, DecoVoxels, Decoration};

pub use dirty::DirtyTracker;

pub use produce::{ChunkProducer, ChunkSource, Detail};

pub use volume::{
  COMP_BRICK_EXTENT, COMP_BRICKS_PER_CHUNK, DEFAULT_VOXEL_PER_METER, DirtyEdit, ResidentChange,
  VolumeGrid, VolumeTransform, Volumes,
};

pub use palette::{
  PALETTE_BITS, PALETTE_ENTRY_COUNT, PALETTE_INDEX_MAX, Palette, PaletteEntry, PaletteFlags,
  PaletteId, PbrOverrides, WaterMaterials, inverted_pct_to_override, override_byte, override_value,
  slider_to_override,
};

pub use scene::{
  Displace, DisplaceFn, FillStats, draw_text, fill_box, fill_box_displaced, fill_bricks,
  fill_bricks_displaced, fill_sphere, fill_sphere_displaced, text_size,
};
