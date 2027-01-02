// SPDX-License-Identifier: Apache-2.0
// The four shuffles over scattered lanes of a warp with a width below 32, for CUDA's 12 types. One source for nvcc and for the emulator.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <string.h>
#define TYPES(f) f(int) f(unsigned int) f(long) f(unsigned long) f(long long) f(unsigned long long) f(float) f(double) f(__half) f(__half2) f(__nv_bfloat16) f(__nv_bfloat162)
#define COUNT(T) +1
constexpr uint32_t kTypes = 0 TYPES(COUNT), kLanes = 32;
struct Case { uint64_t value[32]; uint32_t mask[32], operand[32], way, width, other, ended; };  // mask 0: a lane that does not call. other: a wrong width with which each lane still reads one that calls

template <class T>
__device__ void one(const Case& c, uint8_t* out) {
  const uint32_t lane = threadIdx.x, mask = c.mask[lane], o = c.operand[lane];
#ifdef WRONG_WIDTH
  const int width = int(c.other);
#else
  const int width = int(c.width);
#endif
  if (c.ended >> lane & 1u) return;  // before the others shuffle. Their masks can name it
  if (mask) {
    T v;
    memcpy(&v, &c.value[lane], sizeof v);
    switch (c.way) {
      case 0: v = __shfl_sync(mask, v, int(o), width); break;
      case 1: v = __shfl_up_sync(mask, v, o, width); break;
      case 2: v = __shfl_down_sync(mask, v, o, width); break;
      default: v = __shfl_xor_sync(mask, v, int(o), width);
    }
    memcpy(out + 8 * lane, &v, sizeof v);
  }
  if (!c.ended) __syncwarp();  // the lanes that do not call wait here for the others, so a shuffle that waits for them too never ends
}
__global__ void shuffles(const Case* cases, uint8_t* out, uint32_t n) {
  const uint32_t type = blockIdx.x / n;
  uint32_t t = 0;
#define SHUFFLE(T) if (type == t++) one<T>(cases[blockIdx.x % n], out + 8 * kLanes * blockIdx.x);
  TYPES(SHUFFLE)
}
