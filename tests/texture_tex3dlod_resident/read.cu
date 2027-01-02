// tex3DLod with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE VOLUME
#define LEVELS 4
#define NAME "tex3DLod"
#define READ(T, o, q, r) tex3DLod<T>(o, q.x, q.y, q.z, q.level, r)
#include "../texture/read_resident.cuh"
