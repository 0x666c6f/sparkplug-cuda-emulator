// SPDX-License-Identifier: Apache-2.0
// __shfl_sync in parts of a warp: each of the 12 types, each width, and source lanes that are negative or far past the part. One source for nvcc and for the emulator.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
#define TYPES(f) f(int) f(unsigned int) f(long) f(unsigned long) f(long long) f(unsigned long long) f(float) f(double) f(__half) f(__half2) f(__nv_bfloat16) f(__nv_bfloat162)
#define COUNT(T) +1
constexpr uint32_t kTypes = 0 TYPES(COUNT), kWidths = 6, kSources = 24, kLanes = 32, kFrom = 8 * kLanes, kBlocks = kTypes * kWidths * kSources, kOut = kTypes * kWidths * kSources * kLanes * 8;

/* The lane that lane i names: the same for all, or one of its own. All lanes take part, so each one is defined. */
__host__ __device__ inline int source(uint32_t n, int i) {
  switch (n) {
    case 0: return -1;
    case 1: return -2;
    case 2: return -7;
    case 3: return -16;
    case 4: return -31;
    case 5: return -32;
    case 6: return -33;
    case 7: return -1000003;
    case 8: return INT_MIN;
    case 9: return INT_MIN + 13;
    case 10: return INT_MAX;
    case 11: return 64;
    case 12: return 75;
    case 13: return 255;
    case 14: return 256 + 9;
    case 15: return 65536 + 22;
    case 16: return -i;
    case 17: return -1 - i;
    case 18: return i - 32;
    case 19: return i + 1;          // past the end of a part at its last lane
    case 20: return i - 1;          // before its start at the first
    case 21: return 5 * i - 77;
    case 22: return (i % 2 ? INT_MIN : INT_MAX) - 3 * i * (i % 2 ? -1 : 1);
    default: return 31 - i + 32 * (i - 16);
  }
}
template <class T>
__device__ void one(uint32_t width, uint32_t n, const uint8_t* from, uint8_t* out) {
  const int lane = threadIdx.x;
#ifdef WRONG_WIDTH  // the control: the next width, and half of a whole warp
  width = width == 32 ? 16 : 2 * width;
#endif
  T v;
  memcpy(&v, from + 8 * lane, sizeof v);
  v = __shfl_sync(0xFFFFFFFFu, v, source(n, lane), int(width));
  memcpy(out + 8 * lane, &v, sizeof v);
}
__global__ void shuffles(const uint8_t* from, uint8_t* out) {
  const uint32_t b = blockIdx.x, type = b / (kWidths * kSources), width = 1u << b / kSources % kWidths;
  uint32_t t = 0;
#define SHUFFLE(T) if (type == t++) one<T>(width, b % kSources, from, out + 8 * kLanes * b);
  TYPES(SHUFFLE)
}
/* 8 bytes for each lane. Any two lanes differ in each half of each word of 32 bits, so a lane is known by its answer in all types. */
inline void fill(uint8_t* from) {
  for (uint32_t i = 0; i < kLanes; ++i) {
    const uint16_t v[4] = {uint16_t(0x3C01 + 0x0123 * i), uint16_t(0xC005 - 0x0211 * i), uint16_t(0x1F03 + 0x0307 * i), uint16_t(0x4009 + 0x0105 * i)};
    memcpy(from + 8 * i, v, 8);
  }
}
