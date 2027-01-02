// tex1DGrad on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE LINE
#define LEVELS 4
#define NAME "tex1DGrad"
#define READ(o, q) tex1DGrad<float4>(o, q.x, q.dx[0], q.dy[0])
#include "../texture/read_modes.cuh"
