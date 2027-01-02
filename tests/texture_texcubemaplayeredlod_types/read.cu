// texCubemapLayeredLod into each of the 29 types that CUDA declares for it, on 72 mipmapped textures: see ../texture/read_level_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE CUBE_LAYERS
#define NAME "texCubemapLayeredLod"
#define READ(T, o, q) texCubemapLayeredLod<T>(o, q.x, q.y, q.z, q.layer, q.level)
#include "../texture/read_level_types.cuh"
