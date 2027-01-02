// SPDX-License-Identifier: Apache-2.0
// The macros of <cuda/std/cfloat> read in a kernel: the same source for nvcc and for the emulator.
// cfloat IN OUT: IN has one word that is not read; OUT gets the 25 values as 8-byte words.
#include <cuda/devices>
#include <cuda/hierarchy>
#include <cuda/launch>
#include <cuda/std/cfloat>
#include <cuda/stream>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
template <class T> __device__ uint64_t bits(T v) { uint64_t w = 0; memcpy(&w, &v, sizeof v); return w; }
struct Kernel { __device__ void operator()(uint64_t* o) const {
  if (threadIdx.x != 0) return;
  o[0] = uint64_t(FLT_RADIX);
  o[1] = uint64_t(FLT_MANT_DIG);
  o[2] = uint64_t(DBL_MANT_DIG);
  o[3] = uint64_t(FLT_DIG);
  o[4] = uint64_t(DBL_DIG);
  o[5] = uint64_t(FLT_MIN_EXP);
  o[6] = uint64_t(DBL_MIN_EXP);
  o[7] = uint64_t(FLT_MIN_10_EXP);
  o[8] = uint64_t(DBL_MIN_10_EXP);
  o[9] = uint64_t(FLT_MAX_EXP);
  o[10] = uint64_t(DBL_MAX_EXP);
  o[11] = uint64_t(FLT_MAX_10_EXP);
  o[12] = uint64_t(DBL_MAX_10_EXP);
  o[13] = uint64_t(FLT_DECIMAL_DIG);
  o[14] = uint64_t(DBL_DECIMAL_DIG);
  o[15] = uint64_t(FLT_HAS_SUBNORM);
  o[16] = uint64_t(DBL_HAS_SUBNORM);
  o[17] = bits(float(FLT_MAX));
  o[18] = bits(float(FLT_MIN));
#ifdef FAULT_OFF  // one unit of the last place off
  o[19] = bits(float(FLT_EPSILON)) + 1;
#else
  o[19] = bits(float(FLT_EPSILON));
#endif
  o[20] = bits(float(FLT_TRUE_MIN));
  o[21] = bits(double(DBL_MAX));
  o[22] = bits(double(DBL_MIN));
  o[23] = bits(double(DBL_EPSILON));
  o[24] = bits(double(DBL_TRUE_MIN));
} };
int main(int argc, char** argv) {
  if (argc != 3) return 1;
  cuda::stream stream{cuda::devices[0]}; uint64_t* out; uint64_t h[25]; FILE* to = std::fopen(argv[2], "wb");
  if (!to || cudaMalloc(&out, sizeof h) || cudaMemset(out, 0xC3, sizeof h)) return 1;
  cuda::launch(stream, cuda::make_config(cuda::block_dims<32>(), cuda::grid_dims(1)), Kernel{}, out); stream.sync();
  if (cudaMemcpy(h, out, sizeof h, cudaMemcpyDeviceToHost) || std::fwrite(h, 8, 25, to) != 25) return 1;
  return std::fclose(to);
}
