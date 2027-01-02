// SPDX-License-Identifier: Apache-2.0
// Plain ld, st, atom and red of .shared::cluster through mapa addresses, across the 4 ranks of 2 clusters.
// nvcc builds the inline PTX for a GB10; the host compiler builds the same steps on the emulator's engine
// (emu/ptx_dsmem.h), which the inline-PTX translator calls for these forms. Each block of 32 threads:
//   loads from rank r+1:   u8, s8, u16, s16, u32, u64, v2.u32, v4.u32;
//   stores to rank r+2:    u8, u16, u32, u64, v4.u32;
//   atom on rank r+3:      13 32-bit forms (add, min, max, inc, dec, and, or, xor, exch, cas) and 10 64-bit ones,
//                          each thread on slots of its own, so every old value is fixed;
//   red on rank 0:         11 32-bit forms and add.u64, every thread of the cluster on the same counters, and the
//                          other 7 64-bit forms on a slot of each thread (a GB10 loses contributions when the
//                          threads of a warp aim them at one word of another block: README.md).
// It prints what each thread loaded and got back, then each block's shared memory. --wrong-rank loads from r+3.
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
#include <cstring>
#include <vector>

namespace {

constexpr unsigned kRanks = 4, kBlocks = 8, kThreads = 32;
constexpr unsigned kWords = 5120;          // 20 KiB of shared memory per block
constexpr unsigned kRecord = 13 + 13 + 20;  // loads, 32-bit olds, 64-bit olds as word pairs
constexpr unsigned kOut = kWords + kThreads * kRecord;
// Byte offsets in each block's shared memory.
constexpr unsigned kStore = 1024, kStoreV4 = 1536, kAtom32 = 2048, kAtom64 = 4096, kRed32 = 8192, kRed64 = 8256,
                   kRed64Own = 12288;  // 128 threads of the cluster x 7 forms x 8 bytes

#ifdef __CUDACC__
extern __shared__ __align__(16) uint32_t smem[];
#else
alignas(128) thread_local uint32_t smem[8192];
void region() { emu::shared_region(smem, sizeof smem); }
#endif

__host__ __device__ uint32_t init_word(unsigned cluster, unsigned rank, unsigned w) {
  return (0x9E3779B9u * (w + 1u)) ^ (rank << 24) ^ (cluster << 28) ^ 0x00005A00u;
}
__host__ __device__ uint32_t arg32(unsigned rank, unsigned t, unsigned i) {
  return (0x01234567u * (t + 1u)) ^ (i << 20) ^ (rank << 28) ^ (0x89ABCDEFu >> (i % 7u));
}
__host__ __device__ uint64_t arg64(unsigned rank, unsigned t, unsigned i) {
  return (uint64_t(arg32(rank, t, i)) << 32) ^ arg32(rank, t + 11u, i + 3u) ^ (uint64_t(i) << 61);
}

__device__ uint32_t own(unsigned byte) { return uint32_t(__cvta_generic_to_shared(reinterpret_cast<uint8_t*>(smem) + byte)); }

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
#define LD32(TY, T, SIGNED, v, a) asm volatile("ld.shared::cluster." TY " %0, [%1];" : "=r"(v) : "r"(a) : "memory")
#define LD64(TY, v, a) asm volatile("ld.shared::cluster." TY " %0, [%1];" : "=l"(v) : "r"(a) : "memory")
#define LDV2(v, a) asm volatile("ld.shared::cluster.v2.u32 {%0, %1}, [%2];" : "=r"(v[0]), "=r"(v[1]) : "r"(a) : "memory")
#define LDV4(v, a)                                                                          \
  asm volatile("ld.shared::cluster.v4.u32 {%0, %1, %2, %3}, [%4];"                          \
               : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]) : "r"(a) : "memory")
#define ST16(TY, T, a, v) asm volatile("st.shared::cluster." TY " [%0], %1;" ::"r"(a), "h"(v) : "memory")
#define ST32(TY, a, v) asm volatile("st.shared::cluster." TY " [%0], %1;" ::"r"(a), "r"(v) : "memory")
#define ST64(TY, a, v) asm volatile("st.shared::cluster." TY " [%0], %1;" ::"r"(a), "l"(v) : "memory")
#define STV4(a, v)                                                                          \
  asm volatile("st.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4};" ::"r"(a), "r"(v[0]), "r"(v[1]), "r"(v[2]), \
               "r"(v[3]) : "memory")
#define ATOM32(OPTY, O, SG, old, a, b) \
  asm volatile("atom.shared::cluster." OPTY " %0, [%1], %2;" : "=r"(old) : "r"(a), "r"(b) : "memory")
#define ATOM64(OPTY, O, SG, old, a, b) \
  asm volatile("atom.shared::cluster." OPTY " %0, [%1], %2;" : "=l"(old) : "r"(a), "l"(b) : "memory")
#define CAS32(old, a, b, c) \
  asm volatile("atom.shared::cluster.cas.b32 %0, [%1], %2, %3;" : "=r"(old) : "r"(a), "r"(b), "r"(c) : "memory")
#define CAS64(old, a, b, c) \
  asm volatile("atom.shared::cluster.cas.b64 %0, [%1], %2, %3;" : "=l"(old) : "r"(a), "l"(b), "l"(c) : "memory")
#define RED32(OPTY, O, SG, a, b) asm volatile("red.shared::cluster." OPTY " [%0], %1;" ::"r"(a), "r"(b) : "memory")
#define RED64(OPTY, O, SG, a, b) asm volatile("red.shared::cluster." OPTY " [%0], %1;" ::"r"(a), "l"(b) : "memory")
#else
namespace d = ::emu::ptx::dsmem;
#define LD32(TY, T, SIGNED, v, a)                                                       \
  v = (SIGNED) ? uint32_t(int32_t(std::make_signed_t<T>(d::load<T>(a)))) : uint32_t(d::load<T>(a))
#define LD64(TY, v, a) v = d::load<uint64_t>(a)
#define LDV2(v, a) d::load<uint32_t, 2>(a, v)
#define LDV4(v, a) d::load<uint32_t, 4>(a, v)
#define ST16(TY, T, a, v) d::store<T>(a, T(v))
#define ST32(TY, a, v) d::store<uint32_t>(a, v)
#define ST64(TY, a, v) d::store<uint64_t>(a, v)
#define STV4(a, v) d::store<uint32_t, 4>(a, v)
#define ATOM32(OPTY, O, SG, old, a, b) old = d::rmw<uint32_t, d::Op::O, SG>(a, b)
#define ATOM64(OPTY, O, SG, old, a, b) old = d::rmw<uint64_t, d::Op::O, SG>(a, b)
#define CAS32(old, a, b, c) old = d::cas<uint32_t>(a, b, c)
#define CAS64(old, a, b, c) old = d::cas<uint64_t>(a, b, c)
#define RED32(OPTY, O, SG, a, b) (void)d::rmw<uint32_t, d::Op::O, SG>(a, b)
#define RED64(OPTY, O, SG, a, b) (void)d::rmw<uint64_t, d::Op::O, SG>(a, b)
#endif

KERNEL void dsmem_kernel(uint32_t* out, bool wrong_rank) {
  const unsigned t = threadIdx.x;
  const unsigned rank = __clusterRelativeBlockRank();
  const unsigned cluster = blockIdx.x / kRanks;
  for (unsigned w = t; w < kWords; w += kThreads) smem[w] = init_word(cluster, rank, w);
  __syncthreads();
  if (t == 0) {
    const uint32_t c32[11] = {100u, 0xFFFFFF00u, 0xFFFFFFFFu, 0x7FFFFFFFu, 0u, 0x80000000u, 5u, 0x10000u,
                              0xFFFFFFFFu, 0u, 0x12345678u};
    const uint64_t c64[8] = {uint64_t(1) << 40, ~uint64_t(0), 0x7FFFFFFFFFFFFFFFull, 0u, 0x8000000000000000ull,
                             ~uint64_t(0), 0u, 0x0123456789ABCDEFull};
    for (unsigned k = 0; k < 11; ++k) smem[kRed32 / 4 + k] = c32[k];
    for (unsigned k = 0; k < 8; ++k) reinterpret_cast<uint64_t*>(smem)[kRed64 / 8 + k] = c64[k];
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();

  uint32_t rec[kRecord] = {};
  // Loads from rank r+1 (the control: r+3).
  const uint32_t L = mapa(own(0), (rank + (wrong_rank ? 3u : 1u)) % kRanks);
  LD32("u8", uint8_t, false, rec[0], L + 4u * t + (t & 3u));
  LD32("s8", uint8_t, true, rec[1], L + 4u * t + (t & 3u));
  LD32("u16", uint16_t, false, rec[2], L + 4u * t + 2u * (t & 1u));
  LD32("s16", uint16_t, true, rec[3], L + 4u * t + 2u * (t & 1u));
  LD32("u32", uint32_t, false, rec[4], L + 4u * t);
  uint64_t v64 = 0;
  LD64("u64", v64, L + 8u * t);
  rec[5] = uint32_t(v64);
  rec[6] = uint32_t(v64 >> 32);
  LDV2((rec + 7), L + 8u * ((t + 5u) % 32u));
  LDV4((rec + 9), L + 16u * ((t + 3u) % 16u));

  // Stores to rank r+2.
  const uint32_t S = mapa(own(0), (rank + 2u) % kRanks);
  ST16("u8", uint8_t, S + kStore + 16u * t, uint16_t((t * 7u + rank) & 0xFFu));
  ST16("u16", uint16_t, S + kStore + 16u * t + 2u, uint16_t(0xB000u | (rank << 8) | t));
  ST32("u32", S + kStore + 16u * t + 4u, arg32(rank, t, 40u));
  ST64("u64", S + kStore + 16u * t + 8u, arg64(rank, t, 41u));
  const uint32_t v4[4] = {arg32(rank, t, 42u), arg32(rank, t, 43u), arg32(rank, t, 44u), arg32(rank, t, 45u)};
  STV4(S + kStoreV4 + 16u * t, v4);

  // Atoms with an old value on rank r+3, on slots of this thread alone.
  const uint32_t A = mapa(own(0), (rank + 3u) % kRanks);
  const uint32_t a32 = A + kAtom32 + 64u * t;
  const uint32_t a64 = A + kAtom64 + 128u * t;
  uint32_t* o32 = rec + 13;
  ATOM32("add.u32", Add, false, o32[0], a32 + 0u, arg32(rank, t, 0u));
  ATOM32("add.s32", Add, true, o32[1], a32 + 4u, arg32(rank, t, 1u));
  ATOM32("min.u32", Min, false, o32[2], a32 + 8u, arg32(rank, t, 2u));
  ATOM32("min.s32", Min, true, o32[3], a32 + 12u, arg32(rank, t, 3u));
  ATOM32("max.u32", Max, false, o32[4], a32 + 16u, arg32(rank, t, 4u));
  ATOM32("max.s32", Max, true, o32[5], a32 + 20u, arg32(rank, t, 5u));
  ATOM32("inc.u32", Inc, false, o32[6], a32 + 24u, arg32(rank, t, 6u));
  ATOM32("dec.u32", Dec, false, o32[7], a32 + 28u, arg32(rank, t, 7u));
  ATOM32("and.b32", And, false, o32[8], a32 + 32u, arg32(rank, t, 8u));
  ATOM32("or.b32", Or, false, o32[9], a32 + 36u, arg32(rank, t, 9u));
  ATOM32("xor.b32", Xor, false, o32[10], a32 + 40u, arg32(rank, t, 10u));
  ATOM32("exch.b32", Exch, false, o32[11], a32 + 44u, arg32(rank, t, 11u));
  // cas succeeds on even threads (the slot's own first value) and fails on odd ones.
  const unsigned slot_word = (kAtom32 + 64u * t + 48u) / 4u;
  const uint32_t expect32 = (t & 1u) ? 0u : init_word(cluster, (rank + 3u) % kRanks, slot_word);
  CAS32(o32[12], a32 + 48u, expect32, arg32(rank, t, 12u));
  uint64_t o64[10];
  ATOM64("add.u64", Add, false, o64[0], a64 + 0u, arg64(rank, t, 0u));
  ATOM64("min.u64", Min, false, o64[1], a64 + 8u, arg64(rank, t, 1u));
  ATOM64("min.s64", Min, true, o64[2], a64 + 16u, arg64(rank, t, 2u));
  ATOM64("max.u64", Max, false, o64[3], a64 + 24u, arg64(rank, t, 3u));
  ATOM64("max.s64", Max, true, o64[4], a64 + 32u, arg64(rank, t, 4u));
  ATOM64("and.b64", And, false, o64[5], a64 + 40u, arg64(rank, t, 5u));
  ATOM64("or.b64", Or, false, o64[6], a64 + 48u, arg64(rank, t, 6u));
  ATOM64("xor.b64", Xor, false, o64[7], a64 + 56u, arg64(rank, t, 7u));
  ATOM64("exch.b64", Exch, false, o64[8], a64 + 64u, arg64(rank, t, 8u));
  const unsigned slot64 = (kAtom64 + 128u * t + 72u) / 4u;
  const uint64_t expect64 = (t & 1u) ? 0u
                                     : (uint64_t(init_word(cluster, (rank + 3u) % kRanks, slot64 + 1u)) << 32) |
                                           init_word(cluster, (rank + 3u) % kRanks, slot64);
  CAS64(o64[9], a64 + 72u, expect64, arg64(rank, t, 9u));
  for (unsigned i = 0; i < 10; ++i) {
    rec[26 + 2 * i] = uint32_t(o64[i]);
    rec[27 + 2 * i] = uint32_t(o64[i] >> 32);
  }

  // Reductions by every thread of the cluster on rank 0's counters.
  const uint32_t R = mapa(own(0), 0u);
  const uint32_t r32 = R + kRed32, r64 = R + kRed64;
  const uint32_t b = arg32(rank, t, 20u);
  const uint64_t b64 = arg64(rank, t, 21u);
  RED32("add.u32", Add, false, r32 + 0u, b);
  RED32("add.s32", Add, true, r32 + 4u, b);
  RED32("min.u32", Min, false, r32 + 8u, b);
  RED32("min.s32", Min, true, r32 + 12u, b);
  RED32("max.u32", Max, false, r32 + 16u, b);
  RED32("max.s32", Max, true, r32 + 20u, b);
  RED32("inc.u32", Inc, false, r32 + 24u, 0xFFFFFFFFu);
  RED32("dec.u32", Dec, false, r32 + 28u, 0xFFFFFFFFu);
  RED32("and.b32", And, false, r32 + 32u, b | (1u << (t % 32u)));
  RED32("or.b32", Or, false, r32 + 36u, 1u << ((t + rank * 8u) % 32u));
  RED32("xor.b32", Xor, false, r32 + 40u, b);
  RED64("add.u64", Add, false, r64 + 0u, b64);
  const uint32_t own64 = R + kRed64Own + 56u * (rank * kThreads + t);
  RED64("min.u64", Min, false, own64 + 0u, b64);
  RED64("min.s64", Min, true, own64 + 8u, b64);
  RED64("max.u64", Max, false, own64 + 16u, b64);
  RED64("max.s64", Max, true, own64 + 24u, b64);
  RED64("and.b64", And, false, own64 + 32u, b64 | (uint64_t(1) << ((t + rank * 16u) % 64u)));
  RED64("or.b64", Or, false, own64 + 40u, uint64_t(1) << ((t * 3u + rank * 16u) % 64u));
  RED64("xor.b64", Xor, false, own64 + 48u, b64);

  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  uint32_t* const mine = out + blockIdx.x * kOut;
  for (unsigned w = t; w < kWords; w += kThreads) mine[w] = smem[w];
  for (unsigned i = 0; i < kRecord; ++i) mine[kWords + t * kRecord + i] = rec[i];
}

void require(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "ERROR %s\n", what);
    std::exit(2);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool wrong_rank = false;
  for (int i = 1; i < argc; ++i) {
    if (!wrong_rank && std::strcmp(argv[i], "--wrong-rank") == 0) wrong_rank = true;
    else return 2;
  }
  std::vector<uint32_t> out(size_t(kBlocks) * kOut, 0u);
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim.x = kRanks;
  attr.val.clusterDim.y = attr.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(kThreads), kWords * 4, nullptr, &attr, 1};
#ifdef __CUDACC__
  cudaDeviceProp device{};
  require(cudaGetDeviceProperties(&device, 0) == cudaSuccess && device.major == 12 && device.minor == 1 &&
              std::strstr(device.name, "GB10"),
          "expected NVIDIA GB10");
  std::fprintf(stderr, "DEVICE %s cc=%d.%d\n", device.name, device.major, device.minor);
  uint32_t* d = nullptr;
  require(cudaMalloc(&d, out.size() * 4) == cudaSuccess, "allocate");
  require(cudaMemset(d, 0, out.size() * 4) == cudaSuccess, "clear");
  require(cudaLaunchKernelEx(&cfg, dsmem_kernel, d, wrong_rank) == cudaSuccess, "launch");
  require(cudaDeviceSynchronize() == cudaSuccess, "synchronize");
  require(cudaMemcpy(out.data(), d, out.size() * 4, cudaMemcpyDeviceToHost) == cudaSuccess, "read");
  cudaFree(d);
#else
  emu::blocks_together(kRanks, region);
  require(cudaLaunchKernelEx(&cfg, dsmem_kernel, out.data(), wrong_rank) == cudaSuccess, "launch");
#endif
  for (unsigned b = 0; b < kBlocks; ++b) {
    const uint32_t* const blk = out.data() + size_t(b) * kOut;
    for (unsigned t = 0; t < kThreads; ++t) {
      std::printf("THREAD %u %u", b, t);
      for (unsigned i = 0; i < kRecord; ++i) std::printf(" %08x", blk[kWords + t * kRecord + i]);
      std::putchar('\n');
    }
    for (unsigned w = 0; w < kWords; w += 16) {
      std::printf("SMEM %u %04x", b, w * 4);
      for (unsigned i = 0; i < 16; ++i) std::printf(" %08x", blk[w + i]);
      std::putchar('\n');
    }
  }
  std::printf("dsmem_ptx_engine: %u blocks, %u loads, %u stores, %u atoms, %u reductions per block\n", kBlocks,
              8u * kThreads, 5u * kThreads, 23u * kThreads, 19u * kThreads);
  return 0;
}
