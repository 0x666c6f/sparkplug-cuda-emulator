// tex2D on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE PLANE
#define LEVELS 1
#define NAME "tex2D"
#define READ(o, q) tex2D<float4>(o, q.x, q.y)
#include "../texture/read_modes.cuh"
