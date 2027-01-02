// tex1DLayeredLod on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE LINE_LAYERS
#define LEVELS 4
#define NAME "tex1DLayeredLod"
#define READ(o, q) tex1DLayeredLod<float4>(o, q.x, q.layer, q.level)
#include "../texture/read_modes.cuh"
