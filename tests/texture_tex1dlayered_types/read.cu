// tex1DLayered into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE LINE_LAYERS
#define NAME "tex1DLayered"
#define READ(T, o, q) tex1DLayered<T>(o, q.x, q.layer)
#include "../texture/read_types.cuh"
