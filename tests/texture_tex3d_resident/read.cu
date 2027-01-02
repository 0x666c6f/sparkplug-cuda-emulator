// tex3D with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE VOLUME
#define LEVELS 1
#define NAME "tex3D"
#define READ(T, o, q, r) tex3D<T>(o, q.x, q.y, q.z, r)
#include "../texture/read_resident.cuh"
