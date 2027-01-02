// texCubemapLayered into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE CUBE_LAYERS
#define NAME "texCubemapLayered"
#define READ(T, o, q) texCubemapLayered<T>(o, q.x, q.y, q.z, q.layer)
#include "../texture/read_types.cuh"
