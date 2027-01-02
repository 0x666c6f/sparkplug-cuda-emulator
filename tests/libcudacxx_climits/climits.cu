// SPDX-License-Identifier: Apache-2.0
// The macros of <cuda/std/climits> read in a kernel: the same source for nvcc and for the emulator.
// climits IN OUT: IN has one word that is not read; OUT gets the 16 values as 8-byte words.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/climits>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
template <class T> __device__ uint64_t bits(T v) { uint64_t w = 0; memcpy(&w, &v, sizeof v); return w; }
struct Kernel { __device__ void operator()(uint64_t* o) const {
  if (threadIdx.x != 0) return;
  o[0] = uint64_t(CHAR_BIT);
  o[1] = uint64_t(SCHAR_MIN);
  o[2] = uint64_t(SCHAR_MAX);
  o[3] = uint64_t(UCHAR_MAX);
  o[4] = uint64_t(SHRT_MIN);
  o[5] = uint64_t(SHRT_MAX);
  o[6] = uint64_t(USHRT_MAX);
  o[7] = uint64_t(INT_MIN);
#ifdef FAULT_OFF  // one unit of the last place off
  o[8] = uint64_t(INT_MAX) + 1;
#else
  o[8] = uint64_t(INT_MAX);
#endif
  o[9] = uint64_t(UINT_MAX);
  o[10] = uint64_t(LONG_MIN);
  o[11] = uint64_t(LONG_MAX);
  o[12] = uint64_t(ULONG_MAX);
  o[13] = uint64_t(LLONG_MIN);
  o[14] = uint64_t(LLONG_MAX);
  o[15] = uint64_t(ULLONG_MAX);
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t* out; uint64_t h[16]; FILE* to = std::fopen(argv[2], "wb");
  if (!to || cudaMalloc(&out, sizeof h) || cudaMemset(out, 0xC3, sizeof h)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(1)), Kernel{}, out); stream.sync();
  if (cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost) || std::fwrite(h, 8, 16, to) != 16) return 1;
  return std::fclose(to);
}
