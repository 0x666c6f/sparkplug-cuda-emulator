// tex2DLayeredLod on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE PLANE_LAYERS
#define LEVELS 4
#define NAME "tex2DLayeredLod"
#define READ(o, q) tex2DLayeredLod<float4>(o, q.x, q.y, q.layer, q.level)
#include "../texture/read_modes.cuh"
