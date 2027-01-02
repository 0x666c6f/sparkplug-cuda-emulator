// tex2DLayeredGrad into each of the 29 types that CUDA declares for it, on 72 mipmapped textures: see ../texture/read_level_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE PLANE_LAYERS
#define NAME "tex2DLayeredGrad"
#define READ(T, o, q) tex2DLayeredGrad<T>(o, q.x, q.y, q.layer, two(q.dx), two(q.dy))
#include "../texture/read_level_types.cuh"
