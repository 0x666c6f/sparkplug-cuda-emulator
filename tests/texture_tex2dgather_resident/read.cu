// tex2Dgather with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE GATHER
#define LEVELS 1
#define NAME "tex2Dgather"
#define READ(T, o, q, r) tex2Dgather<T>(o, q.x, q.y, r, q.layer)
#include "../texture/read_resident.cuh"
