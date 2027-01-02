// SPDX-License-Identifier: Apache-2.0
// Atomics on another block's shared memory in a 12-block cluster, the non-portable size a GB10 runs once the kernel
// allows it. The atomic fixtures on main use clusters of 4. Two clusters of 12 blocks: rank r works on the inbox of
// rank (5r + 7) mod 12, a permutation, in a slot of its own (slot r), so every old value and every final word is fixed:
//   32 bits: atomicAdd, atomicSub, atomicMin, atomicMax, atomicInc, atomicDec, atomicExch, atomicCAS (hit), atomicCAS
//   (miss), atomicAnd, atomicOr, atomicXor; 64 bits: atomicAdd, atomicCAS, atomicMin, atomicMax.
// Each block records the old values it got and, after the cluster barrier, all words of its own inbox (guards
// included). One source: nvcc builds it for sm_121a, the host compiler for the emulator.
//   check                 run, compare with the reference computed here, print the summary
//   check --capture       print every block record (the lines a GB10 capture is compared with)
//   check --wrong-rank    rank r works on rank (5r + 8) mod 12 instead: the control has to find it
#ifndef __CUDACC__
#define CUDA_EMU_ENABLE_CLUSTER
#define CUDA_EMU_ATOMICS
#define CUDA_EMU_ATOMIC_ADD_U64
#include "cuda_builtins.h"
#include "launch_ex.h"
#else
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

constexpr unsigned kCluster = 12, kBlocks = 24, kOps32 = 12, kOps64 = 4;
// Inbox: 2 guard words, then kOps32 words for each of the 12 ranks, then 2 guard words; then (8-byte aligned) kOps64
// 64-bit words for each rank, then 1 64-bit guard.
constexpr unsigned kWords32 = 2 + kOps32 * kCluster + 2;
constexpr unsigned kWords64 = kOps64 * kCluster + 1;
constexpr unsigned kBytes = kWords32 * 4 + kWords64 * 8;
static_assert(kWords32 % 2 == 0, "64-bit words stay aligned");

struct Record {
  uint32_t old32[kOps32];
  unsigned long long old64[kOps64];
  uint32_t inbox32[kWords32];
  unsigned long long inbox64[kWords64];
};

__host__ __device__ uint32_t init32(unsigned block, unsigned w) { return 0x40000000u | (block << 16) | (w * 37u); }
__host__ __device__ unsigned long long init64(unsigned block, unsigned w) {
  return 0x8000000000000000ull | (static_cast<unsigned long long>(block) << 40) | (w * 0x10001ull);
}
__host__ __device__ uint32_t arg32(unsigned block, unsigned op) { return 0x00010000u * (op + 1) + block * 3u + 1u; }
__host__ __device__ unsigned long long arg64(unsigned block, unsigned op) {
  return (0x0000000100000000ull * (op + 1)) + block * 5ull + 1ull;
}
__host__ __device__ unsigned peer_of(unsigned rank, bool wrong) { return (5 * rank + (wrong ? 8 : 7)) % kCluster; }

__global__ void k_atomics(Record* records, int wrong) {
  extern __shared__ uint32_t inbox[];
  auto* inbox64 = reinterpret_cast<unsigned long long*>(inbox + kWords32);
  const unsigned block = blockIdx.x, rank = block % kCluster;
  if (threadIdx.x == 0) {
    for (unsigned w = 0; w < kWords32; ++w) inbox[w] = init32(block, w);
    for (unsigned w = 0; w < kWords64; ++w) inbox64[w] = init64(block, w);
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    const unsigned to = peer_of(rank, wrong != 0);
    auto* p = static_cast<uint32_t*>(__cluster_map_shared_rank(inbox + 2 + kOps32 * rank, to));
    auto* q = static_cast<unsigned long long*>(__cluster_map_shared_rank(inbox64 + kOps64 * rank, to));
    Record& r = records[block];
    const unsigned base = block - rank, target = base + to;
    r.old32[0] = atomicAdd(p + 0, arg32(block, 0));
    r.old32[1] = atomicSub(p + 1, arg32(block, 1));
    r.old32[2] = atomicMin(p + 2, arg32(block, 2));
    r.old32[3] = atomicMax(p + 3, arg32(block, 3));
    r.old32[4] = atomicInc(p + 4, 0x40100000u);
    r.old32[5] = atomicDec(p + 5, 0x40100000u);
    r.old32[6] = atomicExch(p + 6, arg32(block, 6));
    r.old32[7] = atomicCAS(p + 7, init32(target, 2 + kOps32 * rank + 7), arg32(block, 7));  // hit
    r.old32[8] = atomicCAS(p + 8, arg32(block, 8), 0xDEADBEEFu);                               // miss
    r.old32[9] = atomicAnd(p + 9, arg32(block, 9) | 0xFF00FF00u);
    r.old32[10] = atomicOr(p + 10, arg32(block, 10));
    r.old32[11] = atomicXor(p + 11, arg32(block, 11));
    r.old64[0] = atomicAdd(q + 0, arg64(block, 0));
    r.old64[1] = atomicCAS(q + 1, init64(target, kOps64 * rank + 1), arg64(block, 1));
    r.old64[2] = atomicMin(q + 2, arg64(block, 2));
    r.old64[3] = atomicMax(q + 3, arg64(block, 3));
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (threadIdx.x == 0) {
    for (unsigned w = 0; w < kWords32; ++w) records[block].inbox32[w] = inbox[w];
    for (unsigned w = 0; w < kWords64; ++w) records[block].inbox64[w] = inbox64[w];
  }
}

#ifndef __CUDACC__
alignas(128) thread_local uint32_t inbox[4096];
#endif

// The reference: what the defined semantics give, with each rank alone on its slots.
void reference(std::vector<Record>& want, bool wrong) {
  for (unsigned b = 0; b < kBlocks; ++b) {
    for (unsigned w = 0; w < kWords32; ++w) want[b].inbox32[w] = init32(b, w);
    for (unsigned w = 0; w < kWords64; ++w) want[b].inbox64[w] = init64(b, w);
  }
  for (unsigned b = 0; b < kBlocks; ++b) {
    const unsigned rank = b % kCluster, t = b - rank + peer_of(rank, wrong);
    uint32_t* w = want[t].inbox32 + 2 + kOps32 * rank;
    unsigned long long* v = want[t].inbox64 + kOps64 * rank;
    Record& r = want[b];
    auto a = [&](unsigned op) { return arg32(b, op); };
    r.old32[0] = w[0], w[0] += a(0);
    r.old32[1] = w[1], w[1] -= a(1);
    r.old32[2] = w[2], w[2] = w[2] < a(2) ? w[2] : a(2);
    r.old32[3] = w[3], w[3] = w[3] > a(3) ? w[3] : a(3);
    r.old32[4] = w[4], w[4] = w[4] >= 0x40100000u ? 0 : w[4] + 1;
    r.old32[5] = w[5], w[5] = (w[5] == 0 || w[5] > 0x40100000u) ? 0x40100000u : w[5] - 1;
    r.old32[6] = w[6], w[6] = a(6);
    r.old32[7] = w[7], w[7] = w[7] == init32(t, 2 + kOps32 * rank + 7) ? a(7) : w[7];
    r.old32[8] = w[8], w[8] = w[8] == a(8) ? 0xDEADBEEFu : w[8];
    r.old32[9] = w[9], w[9] &= a(9) | 0xFF00FF00u;
    r.old32[10] = w[10], w[10] |= a(10);
    r.old32[11] = w[11], w[11] ^= a(11);
    r.old64[0] = v[0], v[0] += arg64(b, 0);
    r.old64[1] = v[1], v[1] = v[1] == init64(t, kOps64 * rank + 1) ? arg64(b, 1) : v[1];
    r.old64[2] = v[2], v[2] = v[2] < arg64(b, 2) ? v[2] : arg64(b, 2);
    r.old64[3] = v[3], v[3] = v[3] > arg64(b, 3) ? v[3] : arg64(b, 3);
  }
}

int launch(std::vector<Record>& got, bool wrong) {
  Record* out = got.data();
#ifdef __CUDACC__
  if (cudaFuncSetAttribute(k_atomics, cudaFuncAttributeNonPortableClusterSizeAllowed, 1) != cudaSuccess) return 2;
  cudaMalloc(&out, kBlocks * sizeof(Record));
  cudaMemset(out, 0, kBlocks * sizeof(Record));
#else
  emu::blocks_together(kCluster, [] { emu::shared_region(inbox, sizeof inbox); });
  emu::shared_region(inbox, sizeof inbox);
  emu::non_portable_clusters(k_atomics, true);
#endif
  cudaLaunchAttribute a{};
  a.id = cudaLaunchAttributeClusterDimension;
  a.val.clusterDim.x = kCluster, a.val.clusterDim.y = 1, a.val.clusterDim.z = 1;
  const cudaLaunchConfig_t cfg{dim3(kBlocks), dim3(32), kBytes, nullptr, &a, 1};
  if (cudaLaunchKernelEx(&cfg, k_atomics, out, wrong ? 1 : 0) != cudaSuccess) return 2;
#ifdef __CUDACC__
  if (cudaDeviceSynchronize() != cudaSuccess) return 2;
  cudaMemcpy(got.data(), out, kBlocks * sizeof(Record), cudaMemcpyDeviceToHost);
  cudaFree(out);
#endif
  return 0;
}

unsigned diff(const Record& x, const Record& y) {
  unsigned n = 0;
  for (unsigned i = 0; i < kOps32; ++i) n += x.old32[i] != y.old32[i];
  for (unsigned i = 0; i < kOps64; ++i) n += x.old64[i] != y.old64[i];
  for (unsigned i = 0; i < kWords32; ++i) n += x.inbox32[i] != y.inbox32[i];
  for (unsigned i = 0; i < kWords64; ++i) n += x.inbox64[i] != y.inbox64[i];
  return n;
}

int main(int argc, char** argv) {
  bool capture = false, wrong = false;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--capture")) capture = true;
    else if (!std::strcmp(argv[i], "--wrong-rank")) wrong = true;
    else return 2;
  }
  std::vector<Record> got(kBlocks), want(kBlocks), wanted_wrong(kBlocks);
  std::memset(got.data(), 0, got.size() * sizeof(Record));
  if (launch(got, wrong)) { std::fprintf(stderr, "ERROR the cluster launch failed\n"); return 2; }
  reference(want, false);
  reference(wanted_wrong, true);
  unsigned bad = 0, bad_wrong = 0;
  for (unsigned b = 0; b < kBlocks; ++b) {
    if (capture) {
      std::printf("BLOCK %s %u", wrong ? "wrong-rank" : "atomics", b);
      for (auto v : got[b].old32) std::printf(" %08x", v);
      for (auto v : got[b].old64) std::printf(" %016llx", v);
      for (auto v : got[b].inbox32) std::printf(" %08x", v);
      for (auto v : got[b].inbox64) std::printf(" %016llx", v);
      std::printf("\n");
    }
    bad += diff(got[b], want[b]);
    bad_wrong += diff(got[b], wanted_wrong[b]);
  }
  constexpr unsigned kFields = kBlocks * (kOps32 + kOps64 + kWords32 + kWords64);
  if (wrong) {
    // The control: the result is exactly the wrong-rank mapping's, and differs from the intended one.
    if (bad_wrong || !bad) {
      std::fprintf(stderr, "FAIL wrong-rank control: %u fields off the wrong mapping, %u off the intended one\n", bad_wrong, bad);
      return 2;
    }
    std::fprintf(stderr, "FAIL: %u of %u fields differ from the intended mapping\n", bad, kFields);
    return 1;
  }
  if (bad) { std::fprintf(stderr, "FAIL: %u of %u fields differ from the reference\n", bad, kFields); return 1; }
  std::printf("cluster_dsmem_atomics_12block: 24 blocks in 2 clusters of 12, 12 32-bit and 4 64-bit atomics on peer "
              "rank (5r + 7) mod 12, %u fields equal to the reference\n", kFields);
  return 0;
}
