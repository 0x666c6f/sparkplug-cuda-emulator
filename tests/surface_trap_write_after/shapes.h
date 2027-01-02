// The shapes of surface_trap_write_after: 4-byte texels, CUDA's surface types, width, height and depth (layers or faces).
#ifndef SURFACE_TRAP_WRITE_AFTER_SHAPES_H
#define SURFACE_TRAP_WRITE_AFTER_SHAPES_H
struct Shape { const char* name; int kind, w, h, d; };
constexpr Shape kShapes[] = {{"1d", 0x01, 4, 1, 1},         {"2d", 0x02, 4, 3, 1},         {"3d", 0x03, 4, 3, 2},
                             {"1d_layered", 0xF1, 4, 1, 3}, {"2d_layered", 0xF2, 4, 3, 3}, {"cubemap", 0x0C, 3, 3, 6},
                             {"cubemap_layered", 0xFC, 3, 3, 12}};
constexpr int kShapeCount = int(sizeof kShapes / sizeof kShapes[0]);
constexpr int kGuard = 256;                  // bytes of guard on each side of the texels
constexpr unsigned kValue = 0xC6B5A493u;     // what every write stores
inline int backing_bytes(const Shape& s) { return 4 * s.w * s.h * s.d; }
#endif
