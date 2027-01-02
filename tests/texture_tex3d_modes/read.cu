// tex3D on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE VOLUME
#define LEVELS 1
#define NAME "tex3D"
#define READ(o, q) tex3D<float4>(o, q.x, q.y, q.z)
#include "../texture/read_modes.cuh"
