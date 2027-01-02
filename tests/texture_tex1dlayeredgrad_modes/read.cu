// tex1DLayeredGrad on FP16 and sRGB texels in every address mode, filter and kind of coordinate: 96 textures, see ../texture/read_modes.cuh.
#define SHAPE LINE_LAYERS
#define LEVELS 4
#define NAME "tex1DLayeredGrad"
#define READ(o, q) tex1DLayeredGrad<float4>(o, q.x, q.layer, q.dx[0], q.dy[0])
#include "../texture/read_modes.cuh"
