// SPDX-License-Identifier: Apache-2.0
// Every ldu spelling of forms.inc in each thread of 2 warps: nvcc builds it for a GB10, the emulator runs the same
// source with its inline PTX translated. Usage: run OUT [SHIFT [CASE]]
//   SHIFT (0 or 1) moves the address of every form: the negative control of each form.
//   CASE, outside the definition of ldu (a GB10 still loads): divergent (each lane its own address), misaligned
//   (ldu.global.u32 two bytes past a word) or written (memory the kernel stored to). The emulator stops on each.
// OUT gets, per thread, kForms records of kRecord bytes.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#include "cuda_builtins.h"
#include "ptx_inline.h"
#include "ptx_traps.h"
#endif

namespace {

template <class T>
__device__ __forceinline__ void keep(unsigned char* to, T value) {
  memcpy(to, &value, sizeof value);
}

#include FORMS

__global__ void ldu_kernel(const unsigned char* in, unsigned char* out, unsigned shift, int which) {
  const unsigned t = threadIdx.x;
  unsigned char* const rec = out + size_t(t) * kForms * kRecord;
  if (which) {
    uint32_t v = 0;
    if (which == 1) {
      asm volatile("ldu.global.u32 %0, [%1];" : "=r"(v) : "l"(uint64_t(in) + 4u * t) : "memory");
    } else if (which == 2) {
      asm volatile("ldu.global.u32 %0, [%1];" : "=r"(v) : "l"(uint64_t(in) + 2u + 4u * shift) : "memory");
    } else {
      if (t == 0) keep(out, 0x12345678u);
      __syncthreads();
      asm volatile("ldu.global.u32 %0, [%1];" : "=r"(v) : "l"(uint64_t(out)) : "memory");
    }
    keep(rec + kRecord, v);
    return;
  }
  all_forms(in, rec, t / 32u, shift);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 4) return 2;
  const unsigned shift = argc > 2 ? unsigned(atoi(argv[2])) : 0u;
  const char* c = argc > 3 ? argv[3] : "";
  const int which = !*c ? 0 : !strcmp(c, "divergent") ? 1 : !strcmp(c, "misaligned") ? 2 : !strcmp(c, "written") ? 3 : -1;
  if (shift > 1 || which < 0) return 2;
  const size_t out_bytes = size_t(kThreads) * kForms * kRecord;
  // Aligned as cudaMalloc's memory is, so that every access is aligned to its size.
  auto* in = static_cast<unsigned char*>(aligned_alloc(256, kInput));
  auto* out = static_cast<unsigned char*>(aligned_alloc(256, (out_bytes + 255) / 256 * 256));
  if (!in || !out) return 2;
  memset(out, 0xa5, out_bytes);
  uint64_t z = 0x243f6a8885a308d3ull;
  for (unsigned i = 0; i < kInput; ++i) {
    z ^= z << 13, z ^= z >> 7, z ^= z << 17;
    in[i] = uint8_t(z >> 24);
  }
#ifdef __CUDACC__
  unsigned char *din, *dout;
  if (cudaMalloc(&din, kInput) || cudaMalloc(&dout, out_bytes)) return 3;
  cudaMemcpy(din, in, kInput, cudaMemcpyHostToDevice);
  cudaMemcpy(dout, out, out_bytes, cudaMemcpyHostToDevice);
  ldu_kernel<<<1, kThreads>>>(din, dout, shift, which);
  if (const cudaError_t e = cudaDeviceSynchronize()) {
    fprintf(stderr, "%d %s\n", int(e), cudaGetErrorString(e));
    return 4;
  }
  cudaMemcpy(out, dout, out_bytes, cudaMemcpyDeviceToHost);
#else
  alignas(128) static thread_local uint32_t storage[1024];
  emu::shared_region(storage, sizeof storage);
  emu::weights(in, kInput);  // ldu reads read-only data
  emu::run_grid(1, kThreads, 0, [&] { ldu_kernel(in, out, shift, which); });
#endif
  FILE* f = fopen(argv[1], "wb");
  return !f || fwrite(out, 1, out_bytes, f) != out_bytes || fclose(f) ? 5 : 0;
}
