// tex2DLayeredLod with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE PLANE_LAYERS
#define LEVELS 4
#define NAME "tex2DLayeredLod"
#define READ(T, o, q, r) tex2DLayeredLod<T>(o, q.x, q.y, q.layer, q.level, r)
#include "../texture/read_resident.cuh"
