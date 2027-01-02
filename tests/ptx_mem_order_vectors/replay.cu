// SPDX-License-Identifier: Apache-2.0
// The 704 memory-ordered vector loads and stores of forms.py, one block for each, 32 lanes with a 32-byte slot each. One source for nvcc and
// for the emulator. replay forms OUT
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#ifdef CUDA_EMU_NVCC
#include "ptx_traps.h"
#endif
#include "kinds.inc"
constexpr unsigned kLanes = 32, kSlot = 32, kBytes = kForms * kLanes * kSlot;

/* A lane loads the vector at its slot, or stores its slot's bytes as a vector into a slot that holds a guard; it writes the 32 bytes it sees. */
__global__ void forms(const unsigned char* src, unsigned char* dst, unsigned char* out) {
  alignas(32) __shared__ unsigned char s_src[kLanes * kSlot], s_dst[kLanes * kSlot];
  const unsigned f = blockIdx.x, t = threadIdx.x, i = (f * kLanes + t) * kSlot;
  memcpy(&s_src[t * kSlot], src + i, kSlot);
  memset(&s_dst[t * kSlot], 0xA5, kSlot);
  __syncthreads();
  const unsigned char* const gsrc = src + i;
  unsigned char* const gdst = dst + i;
  const unsigned ssrc = unsigned(__cvta_generic_to_shared(&s_src[t * kSlot])), sdst = unsigned(__cvta_generic_to_shared(&s_dst[t * kSlot]));
  const void* const vsrc = &s_src[t * kSlot];
  unsigned char* const o = out + i;
  switch (f) {
#include "cases.inc"
  }
  __syncthreads();
  if (kKind[f] == 1) memcpy(o, gdst, kSlot);
  if (kKind[f] == 2) memcpy(o, &s_dst[t * kSlot], kSlot);
}

/* Byte j of lane t of form f: its own bits, and whole elements at the edges in some lanes: NaN payloads, -0, the sign bit, all ones. */
static unsigned char byte(unsigned f, unsigned t, unsigned j) {
  uint64_t x = ((f * 32ull + t) * 32 + j + 1) * 0x9E3779B97F4A7C15ull; x ^= x >> 29;
  static const uint64_t edge[4] = {0x7FF0000000000001ull, 0x8000000000000000ull, ~0ull, 0x7F8000017FC00001ull};
  if (t % 8 < 4) return (unsigned char)(edge[(t + j / 8) % 4] >> (8 * (j % 8)));
  return (unsigned char)(x >> 56);
}

int main(int argc, char** argv) {
  if (argc != 3 || strcmp(argv[1], "forms")) return 2;
  static unsigned char host[kBytes], got[kBytes];
  for (unsigned f = 0; f < kForms; ++f)
    for (unsigned t = 0; t < kLanes; ++t)
      for (unsigned j = 0; j < kSlot; ++j) host[(f * kLanes + t) * kSlot + j] = byte(f, t, j);
  unsigned char *src, *dst, *out;
  if (cudaMalloc(&src, kBytes) || cudaMalloc(&dst, kBytes) || cudaMalloc(&out, kBytes) || cudaMemcpy(src, host, kBytes, cudaMemcpyHostToDevice) ||
      cudaMemset(dst, 0xA5, kBytes) || cudaMemset(out, 0xA5, kBytes)) return 3;
#ifdef CUDA_EMU_NVCC
  alignas(128) static unsigned char region[65536];
  emu::shared_region(region, sizeof region);
  emu::run_grid(dim3(kForms), dim3(kLanes), 0, [&] { forms(src, dst, out); });
#else
  forms<<<kForms, kLanes>>>(src, dst, out);
#endif
  if (cudaDeviceSynchronize() || cudaMemcpy(got, out, kBytes, cudaMemcpyDeviceToHost)) return 5;
  FILE* file = fopen(argv[2], "wb");
  return file && fwrite(got, 1, kBytes, file) == kBytes && !fclose(file) ? 0 : 6;
}
