// tex2DLayeredGrad with isResident into each of the 29 types that CUDA declares for it, on 72 textures: see ../texture/read_resident.cuh.
#define SHAPE PLANE_LAYERS
#define LEVELS 4
#define NAME "tex2DLayeredGrad"
#define READ(T, o, q, r) tex2DLayeredGrad<T>(o, q.x, q.y, q.layer, two(q.dx), two(q.dy), r)
#include "../texture/read_resident.cuh"
