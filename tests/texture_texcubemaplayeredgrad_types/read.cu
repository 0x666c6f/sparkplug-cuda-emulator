// texCubemapLayeredGrad into each of the 29 types that CUDA declares for it, on 72 mipmapped textures: see ../texture/read_level_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE CUBE_LAYERS
#define NAME "texCubemapLayeredGrad"
#define READ(T, o, q) texCubemapLayeredGrad<T>(o, q.x, q.y, q.z, q.layer, four(q.dx), four(q.dy))
#include "../texture/read_level_types.cuh"
