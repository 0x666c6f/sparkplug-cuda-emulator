// tex3DGrad into each of the 29 types that CUDA declares for it, on 72 mipmapped textures: see ../texture/read_level_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE VOLUME
#define NAME "tex3DGrad"
#define READ(T, o, q) tex3DGrad<T>(o, q.x, q.y, q.z, four(q.dx), four(q.dy))
#include "../texture/read_level_types.cuh"
