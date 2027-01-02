// SPDX-License-Identifier: Apache-2.0
// __shfl_xor_sync, __shfl_up_sync and __shfl_down_sync in parts of a warp: each of the 12 types, each width, and operands that lead out of the part, are negative or have more than five bits. One source for nvcc and for the emulator.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
#define TYPES(f) f(int) f(unsigned int) f(long) f(unsigned long) f(long long) f(unsigned long long) f(float) f(double) f(__half) f(__half2) f(__nv_bfloat16) f(__nv_bfloat162)
#define COUNT(T) +1
constexpr uint32_t kWays = 3, kTypes = 0 TYPES(COUNT), kWidths = 6, kSources = 32, kLanes = 32, kFrom = 8 * kLanes, kBlocks = kWays * kTypes * kWidths * kSources, kOut = kWays * kTypes * kWidths * kSources * kLanes * 8;

/* The operand of lane i: the same for all, or one of its own. All lanes take part, so each answer is defined, also where a lane has to keep its own value. */
__host__ __device__ inline int operand(uint32_t n, int i) {
  switch (n) {
    case 0: return 1;               // the partner is past the edge of a part at width 1,
    case 1: return 2;               // at width 2,
    case 2: return 4;               // and so on
    case 3: return 8;
    case 4: return 16;
    case 5: return 3;               // all bits of a part, and all of a part and the next one
    case 6: return 7;
    case 7: return 15;
    case 8: return 31;
    case 9: return 0;
    case 10: return 20;             // over an edge, and to another place
    case 11: return 9;
    case 12: return -1;
    case 13: return -2;
    case 14: return -16;
    case 15: return -32;
    case 16: return -1000003;
    case 17: return INT_MIN;
    case 18: return INT_MIN + 5;
    case 19: return INT_MAX;
    case 20: return 32;
    case 21: return 64 + 17;
    case 22: return 65536 + 6;
    case 23: return i;              // one of its own for each lane
    case 24: return 31 - i;
    case 25: return i ^ (i + 1);
    case 26: return i ^ (i - 1);
    case 27: return -i;
    case 28: return 5 * i - 77;
    case 29: return 1 << i % 5;
    case 30: return i % 2 ? INT_MIN + i : INT_MAX - i;
    default: return 256 * i + 32 - i;
  }
}
template <class T>
__device__ void one(uint32_t way, uint32_t width, uint32_t n, const uint8_t* from, uint8_t* out) {
  const int lane = threadIdx.x;
#ifdef WRONG_WIDTH  // the control: the next width, and half of a whole warp
  width = width == 32 ? 16 : 2 * width;
#endif
  T v;
  memcpy(&v, from + 8 * lane, sizeof v);
  const int o = operand(n, lane);
  if (way == 0) v = __shfl_xor_sync(0xFFFFFFFFu, v, o, int(width));
  if (way == 1) v = __shfl_up_sync(0xFFFFFFFFu, v, (unsigned int)o, int(width));
  if (way == 2) v = __shfl_down_sync(0xFFFFFFFFu, v, (unsigned int)o, int(width));
  memcpy(out + 8 * lane, &v, sizeof v);
}
__global__ void shuffles(const uint8_t* from, uint8_t* out) {
  const uint32_t b = blockIdx.x, way = b / (kTypes * kWidths * kSources), type = b / (kWidths * kSources) % kTypes, width = 1u << b / kSources % kWidths;
  uint32_t t = 0;
#define SHUFFLE(T) if (type == t++) one<T>(way, width, b % kSources, from, out + 8 * kLanes * b);
  TYPES(SHUFFLE)
}
/* 8 bytes for each lane. Any two lanes differ in each half of each word of 32 bits, so a lane is known by its answer in all types. */
inline void fill(uint8_t* from) {
  for (uint32_t i = 0; i < kLanes; ++i) {
    const uint16_t v[4] = {uint16_t(0x3C01 + 0x0123 * i), uint16_t(0xC005 - 0x0211 * i), uint16_t(0x1F03 + 0x0307 * i), uint16_t(0x4009 + 0x0105 * i)};
    memcpy(from + 8 * i, v, 8);
  }
}
