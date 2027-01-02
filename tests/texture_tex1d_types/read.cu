// tex1D into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE LINE
#define NAME "tex1D"
#define READ(T, o, q) tex1D<T>(o, q.x)
#include "../texture/read_types.cuh"
