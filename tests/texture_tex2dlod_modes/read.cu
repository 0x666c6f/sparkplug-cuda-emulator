// tex2DLod on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE PLANE
#define LEVELS 4
#define NAME "tex2DLod"
#define READ(o, q) tex2DLod<float4>(o, q.x, q.y, q.level)
#include "../texture/read_modes.cuh"
