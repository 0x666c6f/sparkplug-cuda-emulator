// tex2DLayered on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE PLANE_LAYERS
#define LEVELS 1
#define NAME "tex2DLayered"
#define READ(o, q) tex2DLayered<float4>(o, q.x, q.y, q.layer)
#include "../texture/read_modes.cuh"
