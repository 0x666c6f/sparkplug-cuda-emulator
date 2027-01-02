// tex1DLod on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE LINE
#define LEVELS 4
#define NAME "tex1DLod"
#define READ(o, q) tex1DLod<float4>(o, q.x, q.level)
#include "../texture/read_modes.cuh"
