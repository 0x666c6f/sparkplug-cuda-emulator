// SPDX-License-Identifier: Apache-2.0
// Written by gen.py: do not change.
constexpr int kForms = 86;
static const int kTexture[kForms] = {0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 0, 0, 1, 1, 2, 3, 4, 0, 0, 3, 4, 4, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 0, 0, 0, 0, 0, 0, 2, 2, 6, 6, 6, 10, 10, 0, 0, 0, 0, 4, 4, 4, 2, 2, 2, 3, 3, 9, 9, 5, 0, 0, 1, 1, 9, 5, 4, 2, 3, 0, 0, 3, 4, 7, 7, 8, 8, 0, 0, 7, 3, 3, 4};
static const char* const kGroup[kForms] = {"2d offset", "2d offset", "1d offset", "1d offset", "1d offset", "a1d offset", "a1d offset", "a2d offset", "a2d offset", "3d offset", "3d offset", "2d level offset", "2d level offset", "1d level offset", "1d level offset", "a1d level offset", "a2d level offset", "3d level offset", "2d grad offset", "2d grad offset", "a2d grad offset", "3d grad offset", "3d grad offset", "tld4 r offset", "tld4 r offset", "tld4 r offset", "tld4 g offset", "tld4 g offset", "tld4 g offset", "tld4 b offset", "tld4 b offset", "tld4 b offset", "tld4 a offset", "tld4 a offset", "tld4 a offset", "2d compare", "2d compare", "2d compare", "2d compare", "2d offset compare", "2d offset compare", "a1d compare", "a1d compare", "cube compare", "cube compare", "cube compare", "acube level compare", "acube level compare", "2d whole", "2d whole", "2d whole offset", "2d whole offset", "", "3d whole offset", "3d whole offset", "", "a1d whole offset", "a1d whole offset", "", "", "", "", "", "2d whole level", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", "", ""};
static const char* const kText[kForms] = {
  "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tex.base.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};",
  "tex.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], {%6};",
  "tex.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], {%6, %7};",
  "tex.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], {%6, %7, %7, %7};",
  "tex.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7};",
  "tex.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %8, %8};",
  "tex.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9};",
  "tex.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10};",
  "tex.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10};",
  "tex.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %11};",
  "tex.level.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};",
  "tex.level.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9, %10, %10};",
  "tex.level.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], %6, {%7};",
  "tex.level.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], %6, {%7, %8};",
  "tex.level.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};",
  "tex.level.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, {%9, %10, %11, %11};",
  "tex.level.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, {%9, %10, %11, %12};",
  "tex.grad.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10}, {%11, %12};",
  "tex.grad.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10}, {%11, %12, %13, %13};",
  "tex.grad.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9}, {%10, %11}, {%12, %13, %14, %14};",
  "tex.grad.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10}, {%11, %12, %13, %13}, {%14, %15, %16, %16};",
  "tex.grad.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10}, {%11, %12, %13, %13}, {%14, %15, %16, %17};",
  "tld4.r.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tld4.r.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};",
  "tld4.r.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;",
  "tld4.g.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tld4.g.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};",
  "tld4.g.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;",
  "tld4.b.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tld4.b.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};",
  "tld4.b.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;",
  "tld4.a.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tld4.a.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};",
  "tld4.a.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;",
  "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}];",
  "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;",
  "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;",
  "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, %8;",
  "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;",
  "tex.level.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;",
  "tex.level.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, %8, %9;",
  "tex.cube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}];",
  "tex.cube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8;",
  "tex.cube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, %9;",
  "tex.level.acube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;",
  "tex.level.acube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9, %10, %11;",
  "tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}];",
  "tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;",
  "tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};",
  "tex.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}];",
  "tex.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10};",
  "tex.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], {%9, %10, %11, %8};",
  "tex.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}];",
  "tex.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7};",
  "tex.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %8, %8};",
  "tex.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];",
  "tex.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9};",
  "tex.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}];",
  "tex.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], {%6};",
  "tex.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, %5];",
  "tex.level.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;",
  "tex.level.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};",
  "tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6;",
  "tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6, {%7};",
  "tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6;",
  "tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6;",
  "tex.level.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, {%9, %10, %11, %11};",
  "tex.level.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};",
  "tex.level.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8;",
  "tex.grad.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10};",
  "tex.grad.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10}, {%11, %12};",
  "tex.grad.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], {%9, %10}, {%11, %12}, {%13, %14};",
  "tex.grad.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], {%9, %10, %11, %11}, {%12, %13, %14, %14};",
  "tex.2d.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tex.2d.v4.u32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tex.2d.v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};",
  "tex.level.2d.v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;",
  "tex.2d.v4.f16.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "tex.2d.v2.f16x2.s32 {%0, %1}, [%2, {%3, %4}], {%5, %6};",
  "tld4.g.2d.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};",
  "{ .reg .pred q; tex.a2d.v4.f32.f32 {%0, %1, %2, %3}|q, [%5, {%6, %7, %8, %8}], {%9, %10}; selp.b32 %4, 1, 0, q; }",
  "{ .reg .pred q; tex.a2d.v4.f32.s32 {%0, %1, %2, %3}|q, [%5, {%6, %7, %8, %8}], {%9, %10}; selp.b32 %4, 1, 0, q; }",
  "{ .reg .pred q; tex.level.3d.v4.f16.s32 {%0, %1, %2, %3}|q, [%5, {%6, %7, %8, %8}], %9, {%10, %11, %12, %12}; selp.b32 %4, 1, 0, q; }",
};
__device__ inline void read(int form, unsigned long long t, const Query& q, unsigned* out) {
  float f[4] = {};
  unsigned r[4] = {}, p = 1;
  unsigned short h[4] = {};
  switch (form) {
    case 0: { asm volatile("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 1: { asm volatile("tex.base.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 2: { asm volatile("tex.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], {%6};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "r"(q.ox)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 3: { asm volatile("tex.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], {%6, %7};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "r"(q.ox), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 4: { asm volatile("tex.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], {%6, %7, %7, %7};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "r"(q.ox), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 5: { asm volatile("tex.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "r"(q.ox)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 6: { asm volatile("tex.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %8, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "r"(q.ox), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 7: { asm volatile("tex.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 8: { asm volatile("tex.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 9: { asm volatile("tex.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z), "r"(q.ox), "r"(q.oy), "r"(q.oz)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 10: { asm volatile("tex.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %11};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z), "r"(q.ox), "r"(q.oy), "r"(q.oz), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 11: { asm volatile("tex.level.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.lf), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 12: { asm volatile("tex.level.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9, %10, %10};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.lf), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 13: { asm volatile("tex.level.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], %6, {%7};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.lf), "r"(q.ox)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 14: { asm volatile("tex.level.1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5}], %6, {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "r"(__float_as_uint(q.lf)), "r"(q.ox), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 15: { asm volatile("tex.level.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.lf), "r"(q.ox), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 16: { asm volatile("tex.level.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, {%9, %10, %11, %11};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.y), "f"(q.lf), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 17: { asm volatile("tex.level.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, {%9, %10, %11, %12};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z), "f"(q.lf), "r"(q.ox), "r"(q.oy), "r"(q.oz), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 18: { asm volatile("tex.grad.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10}, {%11, %12};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dy[0]), "f"(q.dy[1]), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 19: { asm volatile("tex.grad.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10}, {%11, %12, %13, %13};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dy[0]), "f"(q.dy[1]), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 20: { asm volatile("tex.grad.a2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9}, {%10, %11}, {%12, %13, %14, %14};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.y), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dy[0]), "f"(q.dy[1]), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 21: { asm volatile("tex.grad.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10}, {%11, %12, %13, %13}, {%14, %15, %16, %16};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dx[2]), "f"(q.dy[0]), "f"(q.dy[1]), "f"(q.dy[2]), "r"(q.ox), "r"(q.oy), "r"(q.oz)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 22: { asm volatile("tex.grad.3d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10}, {%11, %12, %13, %13}, {%14, %15, %16, %17};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dx[2]), "f"(q.dy[0]), "f"(q.dy[1]), "f"(q.dy[2]), "r"(q.ox), "r"(q.oy), "r"(q.oz), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 23: { asm volatile("tld4.r.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 24: { asm volatile("tld4.r.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 25: { asm volatile("tld4.r.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "f"(q.c)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 26: { asm volatile("tld4.g.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 27: { asm volatile("tld4.g.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 28: { asm volatile("tld4.g.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "f"(q.c)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 29: { asm volatile("tld4.b.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 30: { asm volatile("tld4.b.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 31: { asm volatile("tld4.b.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "f"(q.c)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 32: { asm volatile("tld4.a.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 33: { asm volatile("tld4.a.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 34: { asm volatile("tld4.a.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "f"(q.c)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 35: { asm volatile("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 36: { asm volatile("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.c)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 37: { asm volatile("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.rc)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 38: { asm volatile("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, %8;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.rc), "f"(q.c2)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 39: { asm volatile("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 40: { asm volatile("tex.2d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy), "f"(q.c)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 41: { asm volatile("tex.level.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.lf)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 42: { asm volatile("tex.level.a1d.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, %8, %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.lf), "r"(q.rc), "f"(q.c2)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 43: { asm volatile("tex.cube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 44: { asm volatile("tex.cube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z), "r"(q.rc)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 45: { asm volatile("tex.cube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "f"(q.x), "f"(q.y), "f"(q.z), "r"(q.rc), "f"(q.c2)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 46: { asm volatile("tex.level.acube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.y), "f"(q.z), "f"(q.lf)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 47: { asm volatile("tex.level.acube.v4.f32.f32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], %9, %10, %11;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.y), "f"(q.z), "f"(q.lf), "r"(q.rc), "f"(q.c2)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 48: { asm volatile("tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 49: { asm volatile("tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.rc)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 50: { asm volatile("tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 51: { asm volatile("tex.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 52: { asm volatile("tex.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.iz)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 53: { asm volatile("tex.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9, %10, %10};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.iz), "r"(q.ox), "r"(q.oy), "r"(q.oz)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 54: { asm volatile("tex.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], {%9, %10, %11, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.iz), "r"(q.g), "r"(q.ox), "r"(q.oy), "r"(q.oz)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 55: { asm volatile("tex.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(q.ix)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 56: { asm volatile("tex.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(q.ix), "r"(q.ox)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 57: { asm volatile("tex.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %8, %8};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(q.ix), "r"(q.ox), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 58: { asm volatile("tex.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(q.ix), "r"(q.iy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 59: { asm volatile("tex.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], {%8, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(q.ix), "r"(q.iy), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 60: { asm volatile("tex.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 61: { asm volatile("tex.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], {%6};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.ox)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 62: { asm volatile("tex.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, %5];" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 63: { asm volatile("tex.level.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.li)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 64: { asm volatile("tex.level.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.li), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 65: { asm volatile("tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.li)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 66: { asm volatile("tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6, {%7};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.li), "r"(q.ox)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 67: { asm volatile("tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.li)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 68: { asm volatile("tex.level.1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5}], %6;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.li)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 69: { asm volatile("tex.level.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8, {%9, %10, %11, %11};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.iz), "r"(q.li), "r"(q.ox), "r"(q.oy), "r"(q.oz)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 70: { asm volatile("tex.level.a1d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7, {%8, %9};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(q.ix), "r"(q.li), "r"(q.ox), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 71: { asm volatile("tex.level.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %7}], %8;" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(q.ix), "r"(q.iy), "r"(q.li)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 72: { asm volatile("tex.grad.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(__float_as_uint(q.x)), "r"(__float_as_uint(q.y)), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dy[0]), "f"(q.dy[1])); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 73: { asm volatile("tex.grad.2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8}, {%9, %10}, {%11, %12};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(__float_as_uint(q.x)), "r"(__float_as_uint(q.y)), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dy[0]), "f"(q.dy[1]), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 74: { asm volatile("tex.grad.a2d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], {%9, %10}, {%11, %12}, {%13, %14};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(q.layer), "r"(__float_as_uint(q.x)), "r"(__float_as_uint(q.y)), "r"(q.g), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dy[0]), "f"(q.dy[1]), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 75: { asm volatile("tex.grad.3d.v4.f32.s32 {%0, %1, %2, %3}, [%4, {%5, %6, %7, %8}], {%9, %10, %11, %11}, {%12, %13, %14, %14};" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]) : "l"(t), "r"(__float_as_uint(q.x)), "r"(__float_as_uint(q.y)), "r"(__float_as_uint(q.z)), "r"(q.g), "f"(q.dx[0]), "f"(q.dx[1]), "f"(q.dx[2]), "f"(q.dy[0]), "f"(q.dy[1]), "f"(q.dy[2])); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 76: { asm volatile("tex.2d.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = r[i]; break; }
    case 77: { asm volatile("tex.2d.v4.u32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = r[i]; break; }
    case 78: { asm volatile("tex.2d.v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8, %9, %9};" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.ox), "r"(q.oy), "r"(q.g)); for (int i = 0; i < 4; ++i) out[i] = r[i]; break; }
    case 79: { asm volatile("tex.level.2d.v4.s32.s32 {%0, %1, %2, %3}, [%4, {%5, %6}], %7;" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.li)); for (int i = 0; i < 4; ++i) out[i] = r[i]; break; }
    case 80: { asm volatile("tex.2d.v4.f16.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=h"(h[0]), "=h"(h[1]), "=h"(h[2]), "=h"(h[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = h[i]; break; }
    case 81: { asm volatile("tex.2d.v2.f16x2.s32 {%0, %1}, [%2, {%3, %4}], {%5, %6};" : "=r"(r[0]), "=r"(r[1]) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = r[i]; break; }
    case 82: { asm volatile("tld4.g.2d.v4.u32.f32 {%0, %1, %2, %3}, [%4, {%5, %6}], {%7, %8};" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "l"(t), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = r[i]; break; }
    case 83: { asm volatile("{ .reg .pred q; tex.a2d.v4.f32.f32 {%0, %1, %2, %3}|q, [%5, {%6, %7, %8, %8}], {%9, %10}; selp.b32 %4, 1, 0, q; }" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]), "=r"(p) : "l"(t), "r"(q.layer), "f"(q.x), "f"(q.y), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 84: { asm volatile("{ .reg .pred q; tex.a2d.v4.f32.s32 {%0, %1, %2, %3}|q, [%5, {%6, %7, %8, %8}], {%9, %10}; selp.b32 %4, 1, 0, q; }" : "=f"(f[0]), "=f"(f[1]), "=f"(f[2]), "=f"(f[3]), "=r"(p) : "l"(t), "r"(q.layer), "r"(q.ix), "r"(q.iy), "r"(q.ox), "r"(q.oy)); for (int i = 0; i < 4; ++i) out[i] = __float_as_uint(f[i]); break; }
    case 85: { asm volatile("{ .reg .pred q; tex.level.3d.v4.f16.s32 {%0, %1, %2, %3}|q, [%5, {%6, %7, %8, %8}], %9, {%10, %11, %12, %12}; selp.b32 %4, 1, 0, q; }" : "=h"(h[0]), "=h"(h[1]), "=h"(h[2]), "=h"(h[3]), "=r"(p) : "l"(t), "r"(q.ix), "r"(q.iy), "r"(q.iz), "r"(q.li), "r"(q.ox), "r"(q.oy), "r"(q.oz)); for (int i = 0; i < 4; ++i) out[i] = h[i]; break; }
  }
  out[4] = p;
}
