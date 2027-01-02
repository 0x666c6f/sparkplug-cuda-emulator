// tex1DLayered on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE LINE_LAYERS
#define LEVELS 1
#define NAME "tex1DLayered"
#define READ(o, q) tex1DLayered<float4>(o, q.x, q.layer)
#include "../texture/read_modes.cuh"
