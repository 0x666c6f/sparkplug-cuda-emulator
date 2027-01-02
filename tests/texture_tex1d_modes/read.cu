// tex1D on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE LINE
#define LEVELS 1
#define NAME "tex1D"
#define READ(o, q) tex1D<float4>(o, q.x)
#include "../texture/read_modes.cuh"
