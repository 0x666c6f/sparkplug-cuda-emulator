// tex2DLayered with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE PLANE_LAYERS
#define LEVELS 1
#define NAME "tex2DLayered"
#define READ(T, o, q, r) tex2DLayered<T>(o, q.x, q.y, q.layer, r)
#include "../texture/read_resident.cuh"
