// SPDX-License-Identifier: Apache-2.0
// One source for nvcc and for the emulator. loads OUT: __ldca, __ldcg, __ldcs, __ldcv and __ldlu of 32 types, 32 lanes, each lane at its own place
// of 16 bytes of global memory; the value goes to a cell of 32 bytes between guards. impl OUT: the copies of sm_80_rt.h by the names they are made of,
// __nv_memcpy_async_shared_global_{4,8,16}_impl with 0, half and all of the bytes, into shared memory between guards, and
// __nv_associate_access_property_impl.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_pipeline_primitives.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
extern __device__ void __nv_memcpy_async_shared_global_4_impl(void*, const void*, unsigned);
extern __device__ void __nv_memcpy_async_shared_global_8_impl(void*, const void*, unsigned);
extern __device__ void __nv_memcpy_async_shared_global_16_impl(void*, const void*, unsigned);
extern __device__ void* __nv_associate_access_property_impl(const void*, unsigned long long);
#define TYPES(f)                                                                                                                   \
  f(char) f(signed char) f(unsigned char) f(short) f(unsigned short) f(int) f(unsigned int) f(long) f(unsigned long) f(long long) \
  f(unsigned long long) f(float) f(double) f(char2) f(char4) f(uchar2) f(uchar4) f(short2) f(short4) f(ushort2) f(ushort4) f(int2) \
  f(int4) f(uint2) f(uint4) f(longlong2) f(ulonglong2) f(float2) f(float4) f(double2) f(__half2) f(__nv_bfloat162)
#define COUNT(T) +1
constexpr uint32_t kTypes = 0 TYPES(COUNT), kLoads = 5, kLanes = 32, kCell = 32, kFrom = 16 * kLanes, kOut = kTypes * kLoads * kLanes * kCell;
constexpr uint8_t kGuard = 0xA5;

template <class T>
__device__ T load(uint32_t way, const T* p) {
  if (way == 0) return __ldca(p);
  if (way == 1) return __ldcg(p);
  if (way == 2) return __ldcs(p);
  if (way == 3) return __ldcv(p);
  return __ldlu(p);
}
template <class T>
__device__ void one(uint32_t way, uint32_t lane, const uint8_t* from, uint8_t* cell) {
  const uint32_t at = lane % (16 / sizeof(T)) * sizeof(T);   // every place aligned to the size in the lane's 16 bytes
  const T v = load<T>(way, reinterpret_cast<const T*>(from + at));
  memcpy(cell + 8 + at, &v, sizeof v);                        // the rest of the cell keeps its guard
}
__global__ void loads(const uint8_t* from, uint8_t* out) {
  const uint32_t type = blockIdx.x / kLoads, way = blockIdx.x % kLoads, lane = threadIdx.x;
  uint8_t* const cell = out + (blockIdx.x * kLanes + lane) * kCell;
  uint32_t t = 0;
#define LOAD(T) if (type == t++) one<T>(way, lane, from + 16 * lane, cell);
  TYPES(LOAD)
}
/* The copies: for size 4, 8 and 16 and for 0, half and all of its bytes from global memory, each lane into byte 16 of its own 48 bytes of shared memory. */
constexpr uint32_t kCopies = 9, kCopyCell = 48, kImplOut = kCopies * kLanes * kCopyCell + kLanes * 8;   // a copy lands at byte 16 of its cell
__global__ void copies(const uint8_t* from, uint8_t* out) {
  alignas(16) __shared__ uint8_t s[kCopies * kLanes * kCopyCell];
  const uint32_t lane = threadIdx.x;
  for (uint32_t i = lane; i < sizeof s; i += kLanes) s[i] = kGuard;
  __syncthreads();
  for (uint32_t c = 0; c < kCopies; ++c) {
    const uint32_t size = 4u << (c / 3), bytes = size * (c % 3) / 2;   // 0, half and all
    uint8_t* const to = s + (c * kLanes + lane) * kCopyCell + 16;
    const uint8_t* const src = from + 16 * lane;
    if (size == 4) __nv_memcpy_async_shared_global_4_impl(to, src, bytes);
    if (size == 8) __nv_memcpy_async_shared_global_8_impl(to, src, bytes);
    if (size == 16) __nv_memcpy_async_shared_global_16_impl(to, src, bytes);
  }
  __pipeline_commit();
  __pipeline_wait_prior(0);
  __syncthreads();
  for (uint32_t i = lane; i < sizeof s; i += kLanes) out[i] = s[i];
  const uint8_t* const advised = static_cast<const uint8_t*>(__nv_associate_access_property_impl(from + 16 * lane, 0));
  uint32_t w[2] = {uint32_t(advised == from + 16 * lane), uint32_t(advised[3]) | uint32_t(advised[9]) << 8};
  memcpy(out + sizeof s + 8 * lane, w, 8);
}
/* 16 bytes for each lane, none of them that of a guard: zeros, ones, -0 and signaling NaNs of 16, 32 and 64 bits, and the rest mixed. */
inline void fill(uint8_t* from) {
  for (uint32_t i = 0; i < kFrom; ++i) from[i] = uint8_t(((i / 2 + 1) * 0x9E3779B97F4A7C15ull) >> (i % 2 ? 47 : 21));
  const uint64_t same[] = {0, ~0ull, 0x8000800080008000ull, 0x8000000080000000ull, 0x8000000000000000ull, 0x7C017C017C017C01ull, 0x7F817F817F817F81ull, 0x7F8000017F800001ull, 0xFF800001FF800001ull, 0x7FF0000000000001ull};
  for (uint32_t l = 0; l < sizeof same / 8; ++l) for (int half = 0; half < 2; ++half) memcpy(from + 16 * (3 * l + 1) + 8 * half, same + l, 8);
  for (uint32_t i = 0; i < kFrom; ++i) if (from[i] == kGuard) from[i] = 0x5A;
}
int main(int argc, char** argv) {
  if (argc != 3) return 2;
  const bool impl = !strcmp(argv[1], "impl");
  const size_t bytes = impl ? kImplOut : kOut;
  static uint8_t host[kFrom], got[kOut];
  fill(host);
  uint8_t *from, *out;
  if (cudaMalloc(&from, kFrom) || cudaMalloc(&out, bytes) || cudaMemcpy(from, host, kFrom, cudaMemcpyHostToDevice) || cudaMemset(out, kGuard, bytes)) return 3;
#ifdef CUDA_EMU_NVCC
  alignas(128) static uint8_t region[65536];
  emu::shared_region(region, sizeof region);
  if (impl) emu::run_grid(dim3(1), dim3(kLanes), 0, [&] { copies(from, out); });
  else emu::run_grid(dim3(kTypes * kLoads), dim3(kLanes), 0, [&] { loads(from, out); });
#else
  if (impl) copies<<<1, kLanes>>>(from, out); else loads<<<kTypes * kLoads, kLanes>>>(from, out);
  if (cudaDeviceSynchronize()) return 4;
#endif
  if (cudaMemcpy(got, out, bytes, cudaMemcpyDeviceToHost)) return 5;
  FILE* f = fopen(argv[2], "wb");
  return f && fwrite(got, 1, bytes, f) == bytes && !fclose(f) ? 0 : 6;
}
