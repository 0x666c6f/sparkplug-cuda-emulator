// tex2DGrad with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE PLANE
#define LEVELS 4
#define NAME "tex2DGrad"
#define READ(T, o, q, r) tex2DGrad<T>(o, q.x, q.y, two(q.dx), two(q.dy), r)
#include "../texture/read_resident.cuh"
