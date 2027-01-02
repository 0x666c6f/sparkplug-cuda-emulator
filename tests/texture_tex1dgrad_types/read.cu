// tex1DGrad into each of the 29 types that CUDA declares for it, on 72 mipmapped textures: see ../texture/read_level_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE LINE
#define NAME "tex1DGrad"
#define READ(T, o, q) tex1DGrad<T>(o, q.x, q.dx[0], q.dy[0])
#include "../texture/read_level_types.cuh"
