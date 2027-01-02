// tex3DGrad with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE VOLUME
#define LEVELS 4
#define NAME "tex3DGrad"
#define READ(T, o, q, r) tex3DGrad<T>(o, q.x, q.y, q.z, four(q.dx), four(q.dy), r)
#include "../texture/read_resident.cuh"
