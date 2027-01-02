// tex2Dgather into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE GATHER
#define NAME "tex2Dgather"
#define READ(T, o, q) tex2Dgather<T>(o, q.x, q.y, q.layer)
#include "../texture/read_types.cuh"
