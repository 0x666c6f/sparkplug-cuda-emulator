// tex1DLayeredLod into each of the 29 types that CUDA declares for it, on 72 mipmapped textures: see ../texture/read_level_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE LINE_LAYERS
#define NAME "tex1DLayeredLod"
#define READ(T, o, q) tex1DLayeredLod<T>(o, q.x, q.layer, q.level)
#include "../texture/read_level_types.cuh"
