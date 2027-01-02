// SPDX-License-Identifier: Apache-2.0
// Every form of forms.inc on 2 clusters of 4 blocks of 32 threads: nvcc builds it for a GB10, the emulator runs the
// same source with its inline PTX translated. Usage: run OUT [SHIFT [stop]]
//   SHIFT (0 or 1) moves every form to the next rank, the negative control of each form;
//   misaligned or outside: one thread runs ld.shared::cluster.v4.u32 4 bytes past a 16-byte boundary (a GB10 stops
//   with cudaErrorMisalignedAddress), or ld.shared::cluster.u32 at 0xfffffff0, in no block's window (a GB10 stops
//   with cudaErrorIllegalAddress); the emulator stops with the instruction's name.
// OUT gets, per block, 32 threads x kForms records of kRecord bytes, then the block's kSmem bytes of shared memory.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#ifdef __CUDACC__
#include <cuda_runtime.h>
#else
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "ptx_inline.h"
#include "ptx_traps.h"
#endif

namespace {

template <class T>
__device__ __forceinline__ void keep(unsigned char* to, T value) {
  memcpy(to, &value, sizeof value);
}

__device__ __forceinline__ uint32_t own(unsigned char* sm, unsigned byte) {
  return uint32_t(__cvta_generic_to_shared(sm + byte));
}

__device__ __forceinline__ uint32_t mapa(uint32_t address, uint32_t rank) {
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(address), "r"(rank));
  return out;
}

#include FORMS

constexpr unsigned kBlocks = 8, kThreads = 32, kRanks = 4;
constexpr size_t kOut = size_t(kBlocks) * (kThreads * kForms * kRecord + kSmem);

#ifdef __CUDACC__
extern __shared__ __align__(16) unsigned char dynamic_smem[];
#else
alignas(128) thread_local unsigned char dynamic_smem[2 * kSmem];  // room for the emulator's guard
void region() { emu::shared_region(dynamic_smem, sizeof dynamic_smem); }
#endif

__global__ void forms_kernel(const unsigned char* in, unsigned char* out, unsigned shift, int stop) {
  unsigned char* const sm = dynamic_smem;
  const unsigned t = threadIdx.x, block = blockIdx.x;
  const unsigned rank = __clusterRelativeBlockRank(), cluster = block / kRanks;
  for (unsigned i = t; i < kSmem; i += kThreads) sm[i] = in[size_t(block) * kSmem + i];
  __syncthreads();
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (stop && block == 1 && t == 3) {
    // 4 (shift + 1) bytes on: ptxas cannot see the alignment, so the access reaches the hardware as written.
    const uint32_t at = mapa(own(sm, 64u), 2u) + 4u * (shift + 1u);
    uint32_t v[4];
    if (stop == 1) {
      asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];"
                   : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(at) : "memory");
    } else {
      asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v[0]) : "r"(0xfffffff0u + (at & 0u)) : "memory");
    }
    // Every lane is kept: ptxas narrows a vector load whose other lanes are dead, and the narrow load is aligned.
    unsigned char* const last = out + size_t(kBlocks) * kThreads * kForms * kRecord - 16u;
    for (unsigned i = 0; i < (stop == 1 ? 4u : 1u); ++i) keep(last + 4u * i, v[i]);
  }
  unsigned char* const rec = out + (size_t(block) * kThreads + t) * kForms * kRecord;
  all_forms(in, rec, sm, rank, cluster, block, t, shift);
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  unsigned char* const mine = out + size_t(kBlocks) * kThreads * kForms * kRecord + size_t(block) * kSmem;
  for (unsigned i = t; i < kSmem; i += kThreads) mine[i] = sm[i];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || argc > 4) return 2;
  const unsigned shift = argc > 2 ? unsigned(atoi(argv[2])) : 0u;
  const int stop = argc > 3 ? (strcmp(argv[3], "misaligned") == 0 ? 1 : strcmp(argv[3], "outside") == 0 ? 2 : -1) : 0;
  if (shift > 1 || stop < 0) return 2;
  std::vector<unsigned char> in(kInput), out(kOut, 0xa5);
  uint64_t z = 0x243f6a8885a308d3ull;
  for (auto& b : in) {
    z ^= z << 13, z ^= z >> 7, z ^= z << 17;
    b = uint8_t(z >> 24);
  }
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kRanks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(kThreads), kSmem, nullptr, &attr, 1};
#ifdef __CUDACC__
  unsigned char *din, *dout;
  if (cudaMalloc(&din, in.size()) || cudaMalloc(&dout, out.size())) return 3;
  cudaMemcpy(din, in.data(), in.size(), cudaMemcpyHostToDevice);
  cudaMemcpy(dout, out.data(), out.size(), cudaMemcpyHostToDevice);
  if (cudaLaunchKernelEx(&cfg, forms_kernel, (const unsigned char*)din, dout, shift, stop)) return 3;
  if (const cudaError_t e = cudaDeviceSynchronize()) {
    fprintf(stderr, "%d %s\n", int(e), cudaGetErrorString(e));
    return 4;
  }
  cudaMemcpy(out.data(), dout, out.size(), cudaMemcpyDeviceToHost);
#else
  emu::blocks_together(kRanks, region);
  if (cudaLaunchKernelEx(&cfg, forms_kernel, (const unsigned char*)in.data(), out.data(), shift, stop)) return 3;
#endif
  FILE* f = fopen(argv[1], "wb");
  return !f || fwrite(out.data(), 1, out.size(), f) != out.size() || fclose(f) ? 5 : 0;
}
