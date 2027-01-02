// tex2DLayered into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_types.cuh.   read [LINE]: the bytes of that line too.
#define SHAPE PLANE_LAYERS
#define NAME "tex2DLayered"
#define READ(T, o, q) tex2DLayered<T>(o, q.x, q.y, q.layer)
#include "../texture/read_types.cuh"
