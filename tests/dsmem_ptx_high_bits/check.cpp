// SPDX-License-Identifier: Apache-2.0
// What ld, st and atom .shared::cluster do with a 64-bit address register whose high bits are set, with a misaligned
// address and with one in no window. A cluster of 2 blocks; thread 0 of block 0 aims at rank 1, whose shared bytes
// are i * 7 + 1. One case for each process: check CASE. It prints the launch's error and 12 words: what thread 0 got
// (4 words of a load, 2 of a 64-bit one), the mapa address, and 5 words of rank 1's shared memory from byte 64.
//   0-2   ld.v4.u32, ld.u32, ld.u64 misaligned                  3, 4  ld.u32 with bit 32, bit 40 set
//   5     ld.u32 through a 64-bit register, no high bits       6, 7  atom.add.u32, st.u32 misaligned
//   8     ld.u32 at an address in no window                    9     ld.u32 at byte 4 with bit 32 set
//   10    st.u32 at byte 8 with bit 40 set                     11    atom.add.u32 at byte 12 with bits 32 and 40
//   12    ld.u32 with all 32 high bits set
// A GB10 takes the low 32 bits of the register (gpuq 3086); the emulator's engine (emu/ptx_dsmem.h) does the same.
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#include "cuda_builtins.h"
#include "launch_ex.h"
#include "ptx_dsmem.h"
#include "ptx_inline.h"
#define KERNEL
#else
#include <cuda_runtime.h>
#define KERNEL __global__
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

#ifdef __CUDACC__
extern __shared__ __align__(16) unsigned char sm[];
#else
alignas(128) thread_local unsigned char sm[8192];
void region() { emu::shared_region(sm, sizeof sm); }
#endif

__device__ uint32_t mapa(uint32_t address, uint32_t rank) {
#ifdef __CUDACC__
  uint32_t out;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(out) : "r"(address), "r"(rank));
  return out;
#else
  namespace p = ::emu::ptx;
  return uint32_t(p::address<p::Query::map, p::Space::cluster, false>("mapa.shared::cluster.u32", address, rank));
#endif
}

#ifdef __CUDACC__
#define LD32(R, v, a) asm volatile("ld.shared::cluster.u32 %0, [%1];" : "=r"(v) : R(a) : "memory")
#define LD64(v, a) asm volatile("ld.shared::cluster.u64 %0, [%1];" : "=l"(v) : "r"(a) : "memory")
#define LDV4(v, a)                                                                                        \
  asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), \
               "=r"(v[3]) : "r"(a) : "memory")
#define ST32(R, a, v) asm volatile("st.shared::cluster.u32 [%0], %1;" ::R(a), "r"(v) : "memory")
#define ADD32(R, old, a, b) asm volatile("atom.shared::cluster.add.u32 %0, [%1], %2;" : "=r"(old) : R(a), "r"(b) : "memory")
#else
namespace d = ::emu::ptx::dsmem;
#define LD32(R, v, a) v = d::load<uint32_t>(a)
#define LD64(v, a) v = d::load<uint64_t>(a)
#define LDV4(v, a) d::load<uint32_t, 4>(a, v)
#define ST32(R, a, v) d::store<uint32_t>(a, v)
#define ADD32(R, old, a, b) old = d::rmw<uint32_t, d::Op::Add, false>(a, b)
#endif

KERNEL void high_bits_kernel(uint32_t* out, int c) {
  for (unsigned i = threadIdx.x; i < 1024; i += blockDim.x) sm[i] = uint8_t(i * 7 + 1);
  __syncthreads();
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    const uint32_t at = mapa(uint32_t(__cvta_generic_to_shared(sm + 64)), 1u);
    uint32_t v[4] = {0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu, 0xdeadbeefu};
    uint64_t w = 0xdeadbeefdeadbeefull;
    const uint64_t b32 = 1ull << 32, b40 = 1ull << 40;
    switch (c) {
      case 0: LDV4(v, at + 4u); break;
      case 1: LD32("r", v[0], at + 2u); break;
      case 2: LD64(w, at + 4u); break;
      case 3: LD32("l", v[0], uint64_t(at) | b32); break;
      case 4: LD32("l", v[0], uint64_t(at) | b40); break;
      case 5: LD32("l", v[0], uint64_t(at)); break;
      case 6: ADD32("r", v[0], at + 2u, 1u); break;
      case 7: ST32("r", at + 2u, 0x11223344u); break;
      case 8: LD32("r", v[0], 0xfffffff0u); break;
      case 9: LD32("l", v[0], uint64_t(at + 4u) | b32); break;
      case 10: ST32("l", uint64_t(at + 8u) | b40, 0x11223344u); break;
      case 11: ADD32("l", v[0], uint64_t(at + 12u) | b32 | b40, 0x01010101u); break;
      case 12: LD32("l", v[0], uint64_t(at) | 0xFFFFFFFF00000000ull); break;
    }
    out[0] = v[0], out[1] = v[1], out[2] = v[2], out[3] = v[3];
    out[4] = uint32_t(w), out[5] = uint32_t(w >> 32), out[6] = at;
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (blockIdx.x == 1)
    for (unsigned i = threadIdx.x; i < 32; i += blockDim.x) out[8 + i] = reinterpret_cast<uint32_t*>(sm + 64)[i];
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  const int c = std::atoi(argv[1]);
  if (c < 0 || c > 12) return 2;
  uint32_t h[40] = {};
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = 2;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(2), dim3(32), 1024, nullptr, &attr, 1};
#ifdef __CUDACC__
  uint32_t* dev = nullptr;
  cudaMalloc(&dev, sizeof h);
  cudaMemset(dev, 0, sizeof h);
  cudaError_t e = cudaLaunchKernelEx(&cfg, high_bits_kernel, dev, c);
  if (!e) e = cudaDeviceSynchronize();
  if (!e) cudaMemcpy(h, dev, sizeof h, cudaMemcpyDeviceToHost);
#else
  emu::blocks_together(2, region);
  const cudaError_t e = cudaError_t(cudaLaunchKernelEx(&cfg, high_bits_kernel, h, c));
#endif
  std::printf("case %d: %d %s", c, int(e), cudaGetErrorString(e));
  if (!e)
    for (int i = 0; i < 12; ++i) std::printf(" %08x", h[i]);
  std::printf("\n");
  return 0;
}
