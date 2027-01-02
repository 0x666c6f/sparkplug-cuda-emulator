// texCubemap into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE CUBE
#define NAME "texCubemap"
#define READ(T, o, q) texCubemap<T>(o, q.x, q.y, q.z)
#include "../texture/read_types.cuh"
