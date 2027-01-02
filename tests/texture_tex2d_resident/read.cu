// tex2D with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE PLANE
#define LEVELS 1
#define NAME "tex2D"
#define READ(T, o, q, r) tex2D<T>(o, q.x, q.y, r)
#include "../texture/read_resident.cuh"
