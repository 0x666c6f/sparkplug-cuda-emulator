// tex2DLod with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE PLANE
#define LEVELS 4
#define NAME "tex2DLod"
#define READ(T, o, q, r) tex2DLod<T>(o, q.x, q.y, q.level, r)
#include "../texture/read_resident.cuh"
