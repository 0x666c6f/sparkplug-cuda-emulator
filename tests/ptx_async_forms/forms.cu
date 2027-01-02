// SPDX-License-Identifier: Apache-2.0
// st.async and red.async in the spellings that PTX ISA 9.5 has and tests/ptx_bulk/replay.cu does not: to global memory (.release at .gpu or .sys,
// .mmio.release.sys), and with an mbarrier without .weak, with the state space after the mbarrier, with generic addresses, and of .b128.
// The same source runs on a GB10 with nvcc (README.md) and through tools/inline_ptx.py.   forms global|cluster OUT
#include "../ptx_bulk/common.h"

template <class T, class F>
__host__ __device__ inline T as(F from) {
  T to;
  memcpy(&to, &from, sizeof to);
  return to;
}

constexpr U kGlobal = 90, kCluster = 165, kThreads = 256, kLanes = 32, kBytes = kThreads * 8, kSlots = 64, kCounters = 1024;

/* ---- to global memory: 256 threads, each a store into its own element or an add into one of eight words ---- */
__global__ void global(U form, const U* in, Byte* out) {
  const U t = blockIdx.x * blockDim.x + threadIdx.x, w = in[(t + 3 * form) % 1024], w2 = in[(t + 256 + 5 * form) % 1024];
  const unsigned short h16 = (unsigned short)(w ^ w2 >> 16);
  const float fw = as<float>(w);
  const L d = (L)w2 << 32 | w;
  const double dd = as<double>(d);
  Byte* const o = out;
  switch (form) {
    case 0: asm volatile("st.async.release.gpu.global.b16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.gpu.global.b16
    case 1: asm volatile("st.async.release.gpu.global.u16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.gpu.global.u16
    case 2: asm volatile("st.async.release.gpu.global.s16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.gpu.global.s16
    case 3: asm volatile("st.async.release.gpu.global.b32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.gpu.global.b32
    case 4: asm volatile("st.async.release.gpu.global.u32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.gpu.global.u32
    case 5: asm volatile("st.async.release.gpu.global.s32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.gpu.global.s32
    case 6: asm volatile("st.async.release.gpu.global.f32 [%0], %1;" : : "l"(o + t * 4), "f"(fw) : "memory"); break;  // st.async.release.gpu.global.f32
    case 7: asm volatile("st.async.release.gpu.global.b64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.gpu.global.b64
    case 8: asm volatile("st.async.release.gpu.global.u64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.gpu.global.u64
    case 9: asm volatile("st.async.release.gpu.global.s64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.gpu.global.s64
    case 10: asm volatile("st.async.release.gpu.global.f64 [%0], %1;" : : "l"(o + t * 8), "d"(dd) : "memory"); break;  // st.async.release.gpu.global.f64
    case 11: asm volatile("red.async.release.gpu.global.add.u32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.gpu.global.add.u32
    case 12: asm volatile("red.async.release.gpu.global.add.s32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.gpu.global.add.s32
    case 13: asm volatile("red.async.release.gpu.global.add.u64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.gpu.global.add.u64
    case 14: asm volatile("red.async.release.gpu.global.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.gpu.global.add.s64
    case 15: asm volatile("st.async.release.gpu.b16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.gpu.b16
    case 16: asm volatile("st.async.release.gpu.u16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.gpu.u16
    case 17: asm volatile("st.async.release.gpu.s16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.gpu.s16
    case 18: asm volatile("st.async.release.gpu.b32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.gpu.b32
    case 19: asm volatile("st.async.release.gpu.u32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.gpu.u32
    case 20: asm volatile("st.async.release.gpu.s32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.gpu.s32
    case 21: asm volatile("st.async.release.gpu.f32 [%0], %1;" : : "l"(o + t * 4), "f"(fw) : "memory"); break;  // st.async.release.gpu.f32
    case 22: asm volatile("st.async.release.gpu.b64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.gpu.b64
    case 23: asm volatile("st.async.release.gpu.u64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.gpu.u64
    case 24: asm volatile("st.async.release.gpu.s64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.gpu.s64
    case 25: asm volatile("st.async.release.gpu.f64 [%0], %1;" : : "l"(o + t * 8), "d"(dd) : "memory"); break;  // st.async.release.gpu.f64
    case 26: asm volatile("red.async.release.gpu.add.u32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.gpu.add.u32
    case 27: asm volatile("red.async.release.gpu.add.s32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.gpu.add.s32
    case 28: asm volatile("red.async.release.gpu.add.u64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.gpu.add.u64
    case 29: asm volatile("red.async.release.gpu.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.gpu.add.s64
    case 30: asm volatile("st.async.release.sys.global.b16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.sys.global.b16
    case 31: asm volatile("st.async.release.sys.global.u16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.sys.global.u16
    case 32: asm volatile("st.async.release.sys.global.s16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.sys.global.s16
    case 33: asm volatile("st.async.release.sys.global.b32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.sys.global.b32
    case 34: asm volatile("st.async.release.sys.global.u32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.sys.global.u32
    case 35: asm volatile("st.async.release.sys.global.s32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.sys.global.s32
    case 36: asm volatile("st.async.release.sys.global.f32 [%0], %1;" : : "l"(o + t * 4), "f"(fw) : "memory"); break;  // st.async.release.sys.global.f32
    case 37: asm volatile("st.async.release.sys.global.b64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.sys.global.b64
    case 38: asm volatile("st.async.release.sys.global.u64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.sys.global.u64
    case 39: asm volatile("st.async.release.sys.global.s64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.sys.global.s64
    case 40: asm volatile("st.async.release.sys.global.f64 [%0], %1;" : : "l"(o + t * 8), "d"(dd) : "memory"); break;  // st.async.release.sys.global.f64
    case 41: asm volatile("red.async.release.sys.global.add.u32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.sys.global.add.u32
    case 42: asm volatile("red.async.release.sys.global.add.s32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.sys.global.add.s32
    case 43: asm volatile("red.async.release.sys.global.add.u64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.sys.global.add.u64
    case 44: asm volatile("red.async.release.sys.global.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.sys.global.add.s64
    case 45: asm volatile("st.async.release.sys.b16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.sys.b16
    case 46: asm volatile("st.async.release.sys.u16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.sys.u16
    case 47: asm volatile("st.async.release.sys.s16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.release.sys.s16
    case 48: asm volatile("st.async.release.sys.b32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.sys.b32
    case 49: asm volatile("st.async.release.sys.u32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.sys.u32
    case 50: asm volatile("st.async.release.sys.s32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.release.sys.s32
    case 51: asm volatile("st.async.release.sys.f32 [%0], %1;" : : "l"(o + t * 4), "f"(fw) : "memory"); break;  // st.async.release.sys.f32
    case 52: asm volatile("st.async.release.sys.b64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.sys.b64
    case 53: asm volatile("st.async.release.sys.u64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.sys.u64
    case 54: asm volatile("st.async.release.sys.s64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.release.sys.s64
    case 55: asm volatile("st.async.release.sys.f64 [%0], %1;" : : "l"(o + t * 8), "d"(dd) : "memory"); break;  // st.async.release.sys.f64
    case 56: asm volatile("red.async.release.sys.add.u32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.sys.add.u32
    case 57: asm volatile("red.async.release.sys.add.s32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.release.sys.add.s32
    case 58: asm volatile("red.async.release.sys.add.u64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.sys.add.u64
    case 59: asm volatile("red.async.release.sys.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.release.sys.add.s64
    case 60: asm volatile("st.async.mmio.release.sys.global.b16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.mmio.release.sys.global.b16
    case 61: asm volatile("st.async.mmio.release.sys.global.u16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.mmio.release.sys.global.u16
    case 62: asm volatile("st.async.mmio.release.sys.global.s16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.mmio.release.sys.global.s16
    case 63: asm volatile("st.async.mmio.release.sys.global.b32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.mmio.release.sys.global.b32
    case 64: asm volatile("st.async.mmio.release.sys.global.u32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.mmio.release.sys.global.u32
    case 65: asm volatile("st.async.mmio.release.sys.global.s32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.mmio.release.sys.global.s32
    case 66: asm volatile("st.async.mmio.release.sys.global.f32 [%0], %1;" : : "l"(o + t * 4), "f"(fw) : "memory"); break;  // st.async.mmio.release.sys.global.f32
    case 67: asm volatile("st.async.mmio.release.sys.global.b64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.mmio.release.sys.global.b64
    case 68: asm volatile("st.async.mmio.release.sys.global.u64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.mmio.release.sys.global.u64
    case 69: asm volatile("st.async.mmio.release.sys.global.s64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.mmio.release.sys.global.s64
    case 70: asm volatile("st.async.mmio.release.sys.global.f64 [%0], %1;" : : "l"(o + t * 8), "d"(dd) : "memory"); break;  // st.async.mmio.release.sys.global.f64
    case 71: asm volatile("red.async.mmio.release.sys.global.add.u32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.mmio.release.sys.global.add.u32
    case 72: asm volatile("red.async.mmio.release.sys.global.add.s32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.mmio.release.sys.global.add.s32
    case 73: asm volatile("red.async.mmio.release.sys.global.add.u64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.mmio.release.sys.global.add.u64
    case 74: asm volatile("red.async.mmio.release.sys.global.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.mmio.release.sys.global.add.s64
    case 75: asm volatile("st.async.mmio.release.sys.b16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.mmio.release.sys.b16
    case 76: asm volatile("st.async.mmio.release.sys.u16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.mmio.release.sys.u16
    case 77: asm volatile("st.async.mmio.release.sys.s16 [%0], %1;" : : "l"(o + t * 2), "h"(h16) : "memory"); break;  // st.async.mmio.release.sys.s16
    case 78: asm volatile("st.async.mmio.release.sys.b32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.mmio.release.sys.b32
    case 79: asm volatile("st.async.mmio.release.sys.u32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.mmio.release.sys.u32
    case 80: asm volatile("st.async.mmio.release.sys.s32 [%0], %1;" : : "l"(o + t * 4), "r"(w) : "memory"); break;  // st.async.mmio.release.sys.s32
    case 81: asm volatile("st.async.mmio.release.sys.f32 [%0], %1;" : : "l"(o + t * 4), "f"(fw) : "memory"); break;  // st.async.mmio.release.sys.f32
    case 82: asm volatile("st.async.mmio.release.sys.b64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.mmio.release.sys.b64
    case 83: asm volatile("st.async.mmio.release.sys.u64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.mmio.release.sys.u64
    case 84: asm volatile("st.async.mmio.release.sys.s64 [%0], %1;" : : "l"(o + t * 8), "l"(d) : "memory"); break;  // st.async.mmio.release.sys.s64
    case 85: asm volatile("st.async.mmio.release.sys.f64 [%0], %1;" : : "l"(o + t * 8), "d"(dd) : "memory"); break;  // st.async.mmio.release.sys.f64
    case 86: asm volatile("red.async.mmio.release.sys.add.u32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.mmio.release.sys.add.u32
    case 87: asm volatile("red.async.mmio.release.sys.add.s32 [%0], %1;" : : "l"(o + t % 8 * 8), "r"(w) : "memory"); break;  // red.async.mmio.release.sys.add.s32
    case 88: asm volatile("red.async.mmio.release.sys.add.u64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.mmio.release.sys.add.u64
    case 89: asm volatile("red.async.mmio.release.sys.add.s64 [%0], %1;" : : "l"(o + t % 8 * 8), "l"(d) : "memory"); break;  // red.async.mmio.release.sys.add.s64
  }
}

/* ---- with an mbarrier: the 32 lanes of block 0 of a cluster of two into the shared memory of block 1, which waits for the bytes ---- */
__device__ inline U done(U word) {
  U yes;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], 0; selp.u32 %0, 1, 0, p; }" : "=r"(yes) : "r"(word) : "memory");
  return yes;
}
struct Sizes { U bytes[kCluster]; };
__global__ void cluster(U form, const U* in, Byte* out, Sizes sizes) {
  SHARED
  const U rank = __clusterRelativeBlockRank(), t = threadIdx.x;
  if (rank == 1) {
    for (U i = kSlots + t; i < 2048; i += kLanes) smem[i] = Byte(in[(i / 4 + form) % 1024] >> (i % 4 * 8));
    if (!t) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" : : "r"(at(smem)), "r"(kLanes) : "memory");
      asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
  if (rank == 0) {
    const U w = in[t * 3 + form % 7], w1 = in[t * 3 + 1 + form % 5], w2 = in[t * 3 + 2], w3 = ~w ^ t;
    const U bound = in[(t % 8 + form) % 1024] >> 24;  // inc and dec: the lanes of one word with one bound, so that their order does not matter
    const float fw = as<float>(w), fw1 = as<float>(w1), fw2 = as<float>(w2), fw3 = as<float>(w3);
    const L d = (L)w1 << 32 | w, d1 = (L)w3 << 32 | w2;
    const double dd = as<double>(d), dd1 = as<double>(d1);
    const unsigned __int128 q = (unsigned __int128)d1 << 64 | d;
    Byte* const slot = smem + kSlots + 16 * t;
    Byte* const counter = smem + kCounters + 8 * (t % 8);
    const U s = at(__cluster_map_shared_rank(slot, 1)), sc = at(__cluster_map_shared_rank(counter, 1)), sw = at(__cluster_map_shared_rank(smem, 1));
    const L g = (L)(uintptr_t)__cluster_map_shared_rank(slot, 1), gc = (L)(uintptr_t)__cluster_map_shared_rank(counter, 1), gw = (L)(uintptr_t)__cluster_map_shared_rank(smem, 1);
    asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;" : : "r"(sw), "r"(sizes.bytes[form]) : "memory");
    switch (form) {
      case 0: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 1: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 2: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.s32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 3: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" : : "r"(s), "f"(fw), "r"(sw) : "memory"); break;
      case 4: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 5: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.u64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 6: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.s64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 7: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.f64 [%0], %1, [%2];" : : "r"(s), "d"(dd), "r"(sw) : "memory"); break;
      case 8: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b128 [%0], %1, [%2];" : : "r"(s), "q"(q), "r"(sw) : "memory"); break;
      case 9: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 10: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 11: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.s32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 12: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" : : "r"(s), "f"(fw), "f"(fw1), "r"(sw) : "memory"); break;
      case 13: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 14: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 15: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.s64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 16: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f64 [%0], {%1, %2}, [%3];" : : "r"(s), "d"(dd), "d"(dd1), "r"(sw) : "memory"); break;
      case 17: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 18: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 19: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.s32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 20: asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "f"(fw), "f"(fw1), "f"(fw2), "f"(fw3), "r"(sw) : "memory"); break;
      case 21: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.b32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 22: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.u32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 23: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.s32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 24: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.f32 [%0], %1, [%2];" : : "r"(s), "f"(fw), "r"(sw) : "memory"); break;
      case 25: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.b64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 26: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.u64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 27: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.s64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 28: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.f64 [%0], %1, [%2];" : : "r"(s), "d"(dd), "r"(sw) : "memory"); break;
      case 29: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.b128 [%0], %1, [%2];" : : "r"(s), "q"(q), "r"(sw) : "memory"); break;
      case 30: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.b32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 31: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.u32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 32: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.s32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 33: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.f32 [%0], {%1, %2}, [%3];" : : "r"(s), "f"(fw), "f"(fw1), "r"(sw) : "memory"); break;
      case 34: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.b64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 35: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.u64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 36: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.s64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 37: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.f64 [%0], {%1, %2}, [%3];" : : "r"(s), "d"(dd), "d"(dd1), "r"(sw) : "memory"); break;
      case 38: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 39: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 40: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.s32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 41: asm volatile("st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "f"(fw), "f"(fw1), "f"(fw2), "f"(fw3), "r"(sw) : "memory"); break;
      case 42: asm volatile("st.async.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" : : "l"(g), "r"(w), "l"(gw) : "memory"); break;
      case 43: asm volatile("st.async.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];" : : "l"(g), "r"(w), "l"(gw) : "memory"); break;
      case 44: asm volatile("st.async.mbarrier::complete_tx::bytes.s32 [%0], %1, [%2];" : : "l"(g), "r"(w), "l"(gw) : "memory"); break;
      case 45: asm volatile("st.async.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" : : "l"(g), "f"(fw), "l"(gw) : "memory"); break;
      case 46: asm volatile("st.async.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];" : : "l"(g), "l"(d), "l"(gw) : "memory"); break;
      case 47: asm volatile("st.async.mbarrier::complete_tx::bytes.u64 [%0], %1, [%2];" : : "l"(g), "l"(d), "l"(gw) : "memory"); break;
      case 48: asm volatile("st.async.mbarrier::complete_tx::bytes.s64 [%0], %1, [%2];" : : "l"(g), "l"(d), "l"(gw) : "memory"); break;
      case 49: asm volatile("st.async.mbarrier::complete_tx::bytes.f64 [%0], %1, [%2];" : : "l"(g), "d"(dd), "l"(gw) : "memory"); break;
      case 50: asm volatile("st.async.mbarrier::complete_tx::bytes.b128 [%0], %1, [%2];" : : "l"(g), "q"(q), "l"(gw) : "memory"); break;
      case 51: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" : : "l"(g), "r"(w), "r"(w1), "l"(gw) : "memory"); break;
      case 52: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];" : : "l"(g), "r"(w), "r"(w1), "l"(gw) : "memory"); break;
      case 53: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.s32 [%0], {%1, %2}, [%3];" : : "l"(g), "r"(w), "r"(w1), "l"(gw) : "memory"); break;
      case 54: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" : : "l"(g), "f"(fw), "f"(fw1), "l"(gw) : "memory"); break;
      case 55: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.b64 [%0], {%1, %2}, [%3];" : : "l"(g), "l"(d), "l"(d1), "l"(gw) : "memory"); break;
      case 56: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.u64 [%0], {%1, %2}, [%3];" : : "l"(g), "l"(d), "l"(d1), "l"(gw) : "memory"); break;
      case 57: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.s64 [%0], {%1, %2}, [%3];" : : "l"(g), "l"(d), "l"(d1), "l"(gw) : "memory"); break;
      case 58: asm volatile("st.async.mbarrier::complete_tx::bytes.v2.f64 [%0], {%1, %2}, [%3];" : : "l"(g), "d"(dd), "d"(dd1), "l"(gw) : "memory"); break;
      case 59: asm volatile("st.async.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "r"(w), "r"(w1), "r"(w2), "r"(w3), "l"(gw) : "memory"); break;
      case 60: asm volatile("st.async.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "r"(w), "r"(w1), "r"(w2), "r"(w3), "l"(gw) : "memory"); break;
      case 61: asm volatile("st.async.mbarrier::complete_tx::bytes.v4.s32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "r"(w), "r"(w1), "r"(w2), "r"(w3), "l"(gw) : "memory"); break;
      case 62: asm volatile("st.async.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "f"(fw), "f"(fw1), "f"(fw2), "f"(fw3), "l"(gw) : "memory"); break;
      case 63: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 64: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 65: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.s32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 66: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" : : "r"(s), "f"(fw), "r"(sw) : "memory"); break;
      case 67: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 68: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.u64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 69: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.s64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 70: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f64 [%0], %1, [%2];" : : "r"(s), "d"(dd), "r"(sw) : "memory"); break;
      case 71: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b128 [%0], %1, [%2];" : : "r"(s), "q"(q), "r"(sw) : "memory"); break;
      case 72: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 73: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 74: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.s32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 75: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" : : "r"(s), "f"(fw), "f"(fw1), "r"(sw) : "memory"); break;
      case 76: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 77: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.u64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 78: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.s64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 79: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f64 [%0], {%1, %2}, [%3];" : : "r"(s), "d"(dd), "d"(dd1), "r"(sw) : "memory"); break;
      case 80: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 81: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 82: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.s32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 83: asm volatile("st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "f"(fw), "f"(fw1), "f"(fw2), "f"(fw3), "r"(sw) : "memory"); break;
      case 84: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.b32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 85: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.u32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 86: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.s32 [%0], %1, [%2];" : : "r"(s), "r"(w), "r"(sw) : "memory"); break;
      case 87: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.f32 [%0], %1, [%2];" : : "r"(s), "f"(fw), "r"(sw) : "memory"); break;
      case 88: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.b64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 89: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.u64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 90: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.s64 [%0], %1, [%2];" : : "r"(s), "l"(d), "r"(sw) : "memory"); break;
      case 91: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.f64 [%0], %1, [%2];" : : "r"(s), "d"(dd), "r"(sw) : "memory"); break;
      case 92: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.b128 [%0], %1, [%2];" : : "r"(s), "q"(q), "r"(sw) : "memory"); break;
      case 93: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.b32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 94: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.u32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 95: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.s32 [%0], {%1, %2}, [%3];" : : "r"(s), "r"(w), "r"(w1), "r"(sw) : "memory"); break;
      case 96: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.f32 [%0], {%1, %2}, [%3];" : : "r"(s), "f"(fw), "f"(fw1), "r"(sw) : "memory"); break;
      case 97: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.b64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 98: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.u64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 99: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.s64 [%0], {%1, %2}, [%3];" : : "r"(s), "l"(d), "l"(d1), "r"(sw) : "memory"); break;
      case 100: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.f64 [%0], {%1, %2}, [%3];" : : "r"(s), "d"(dd), "d"(dd1), "r"(sw) : "memory"); break;
      case 101: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 102: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 103: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.s32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "r"(w), "r"(w1), "r"(w2), "r"(w3), "r"(sw) : "memory"); break;
      case 104: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" : : "r"(s), "f"(fw), "f"(fw1), "f"(fw2), "f"(fw3), "r"(sw) : "memory"); break;
      case 105: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" : : "l"(g), "r"(w), "l"(gw) : "memory"); break;
      case 106: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.u32 [%0], %1, [%2];" : : "l"(g), "r"(w), "l"(gw) : "memory"); break;
      case 107: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.s32 [%0], %1, [%2];" : : "l"(g), "r"(w), "l"(gw) : "memory"); break;
      case 108: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.f32 [%0], %1, [%2];" : : "l"(g), "f"(fw), "l"(gw) : "memory"); break;
      case 109: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.b64 [%0], %1, [%2];" : : "l"(g), "l"(d), "l"(gw) : "memory"); break;
      case 110: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.u64 [%0], %1, [%2];" : : "l"(g), "l"(d), "l"(gw) : "memory"); break;
      case 111: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.s64 [%0], %1, [%2];" : : "l"(g), "l"(d), "l"(gw) : "memory"); break;
      case 112: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.f64 [%0], %1, [%2];" : : "l"(g), "d"(dd), "l"(gw) : "memory"); break;
      case 113: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.b128 [%0], %1, [%2];" : : "l"(g), "q"(q), "l"(gw) : "memory"); break;
      case 114: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" : : "l"(g), "r"(w), "r"(w1), "l"(gw) : "memory"); break;
      case 115: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.u32 [%0], {%1, %2}, [%3];" : : "l"(g), "r"(w), "r"(w1), "l"(gw) : "memory"); break;
      case 116: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.s32 [%0], {%1, %2}, [%3];" : : "l"(g), "r"(w), "r"(w1), "l"(gw) : "memory"); break;
      case 117: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" : : "l"(g), "f"(fw), "f"(fw1), "l"(gw) : "memory"); break;
      case 118: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.b64 [%0], {%1, %2}, [%3];" : : "l"(g), "l"(d), "l"(d1), "l"(gw) : "memory"); break;
      case 119: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.u64 [%0], {%1, %2}, [%3];" : : "l"(g), "l"(d), "l"(d1), "l"(gw) : "memory"); break;
      case 120: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.s64 [%0], {%1, %2}, [%3];" : : "l"(g), "l"(d), "l"(d1), "l"(gw) : "memory"); break;
      case 121: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v2.f64 [%0], {%1, %2}, [%3];" : : "l"(g), "d"(dd), "d"(dd1), "l"(gw) : "memory"); break;
      case 122: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v4.b32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "r"(w), "r"(w1), "r"(w2), "r"(w3), "l"(gw) : "memory"); break;
      case 123: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v4.u32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "r"(w), "r"(w1), "r"(w2), "r"(w3), "l"(gw) : "memory"); break;
      case 124: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v4.s32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "r"(w), "r"(w1), "r"(w2), "r"(w3), "l"(gw) : "memory"); break;
      case 125: asm volatile("st.async.weak.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" : : "l"(g), "f"(fw), "f"(fw1), "f"(fw2), "f"(fw3), "l"(gw) : "memory"); break;
      case 126: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 127: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.s32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 128: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.min.u32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 129: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.max.u32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 130: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.min.s32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 131: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.max.s32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 132: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.inc.u32 [%0], %1, [%2];" : : "r"(sc), "r"(bound), "r"(sw) : "memory"); break;
      case 133: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.dec.u32 [%0], %1, [%2];" : : "r"(sc), "r"(bound), "r"(sw) : "memory"); break;
      case 134: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.and.b32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 135: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.or.b32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 136: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.xor.b32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 137: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u64 [%0], %1, [%2];" : : "r"(sc), "l"(d), "r"(sw) : "memory"); break;
      case 138: asm volatile("red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.s64 [%0], %1, [%2];" : : "r"(sc), "l"(d), "r"(sw) : "memory"); break;
      case 139: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.u32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 140: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.s32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 141: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.min.u32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 142: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.max.u32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 143: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.min.s32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 144: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.max.s32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 145: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.inc.u32 [%0], %1, [%2];" : : "r"(sc), "r"(bound), "r"(sw) : "memory"); break;
      case 146: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.dec.u32 [%0], %1, [%2];" : : "r"(sc), "r"(bound), "r"(sw) : "memory"); break;
      case 147: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.and.b32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 148: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.or.b32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 149: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.xor.b32 [%0], %1, [%2];" : : "r"(sc), "r"(w), "r"(sw) : "memory"); break;
      case 150: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.u64 [%0], %1, [%2];" : : "r"(sc), "l"(d), "r"(sw) : "memory"); break;
      case 151: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.s64 [%0], %1, [%2];" : : "r"(sc), "l"(d), "r"(sw) : "memory"); break;
      case 152: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.u32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 153: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.s32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 154: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.min.u32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 155: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.max.u32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 156: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.min.s32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 157: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.max.s32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 158: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.inc.u32 [%0], %1, [%2];" : : "l"(gc), "r"(bound), "l"(gw) : "memory"); break;
      case 159: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.dec.u32 [%0], %1, [%2];" : : "l"(gc), "r"(bound), "l"(gw) : "memory"); break;
      case 160: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.and.b32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 161: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.or.b32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 162: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.xor.b32 [%0], %1, [%2];" : : "l"(gc), "r"(w), "l"(gw) : "memory"); break;
      case 163: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.u64 [%0], %1, [%2];" : : "l"(gc), "l"(d), "l"(gw) : "memory"); break;
      case 164: asm volatile("red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.s64 [%0], %1, [%2];" : : "l"(gc), "l"(d), "l"(gw) : "memory"); break;
    }
  } else {
    while (!done(at(smem))) {}
    for (U i = t; i < 2048; i += kLanes) out[i] = i < kSlots ? 0 : smem[i];  // not the mbarrier, whose bits are the hardware's own
  }
  __cluster_barrier_arrive();
  __cluster_barrier_wait();
}

const char* const kGlobalNames[] = {"st.async.release.gpu.global.b16", "st.async.release.gpu.global.u16", "st.async.release.gpu.global.s16", "st.async.release.gpu.global.b32", "st.async.release.gpu.global.u32", "st.async.release.gpu.global.s32", "st.async.release.gpu.global.f32", "st.async.release.gpu.global.b64", "st.async.release.gpu.global.u64", "st.async.release.gpu.global.s64", "st.async.release.gpu.global.f64", "red.async.release.gpu.global.add.u32", "red.async.release.gpu.global.add.s32", "red.async.release.gpu.global.add.u64", "red.async.release.gpu.global.add.s64", "st.async.release.gpu.b16", "st.async.release.gpu.u16", "st.async.release.gpu.s16", "st.async.release.gpu.b32", "st.async.release.gpu.u32", "st.async.release.gpu.s32", "st.async.release.gpu.f32", "st.async.release.gpu.b64", "st.async.release.gpu.u64", "st.async.release.gpu.s64", "st.async.release.gpu.f64", "red.async.release.gpu.add.u32", "red.async.release.gpu.add.s32", "red.async.release.gpu.add.u64", "red.async.release.gpu.add.s64", "st.async.release.sys.global.b16", "st.async.release.sys.global.u16", "st.async.release.sys.global.s16", "st.async.release.sys.global.b32", "st.async.release.sys.global.u32", "st.async.release.sys.global.s32", "st.async.release.sys.global.f32", "st.async.release.sys.global.b64", "st.async.release.sys.global.u64", "st.async.release.sys.global.s64", "st.async.release.sys.global.f64", "red.async.release.sys.global.add.u32", "red.async.release.sys.global.add.s32", "red.async.release.sys.global.add.u64", "red.async.release.sys.global.add.s64", "st.async.release.sys.b16", "st.async.release.sys.u16", "st.async.release.sys.s16", "st.async.release.sys.b32", "st.async.release.sys.u32", "st.async.release.sys.s32", "st.async.release.sys.f32", "st.async.release.sys.b64", "st.async.release.sys.u64", "st.async.release.sys.s64", "st.async.release.sys.f64", "red.async.release.sys.add.u32", "red.async.release.sys.add.s32", "red.async.release.sys.add.u64", "red.async.release.sys.add.s64", "st.async.mmio.release.sys.global.b16", "st.async.mmio.release.sys.global.u16", "st.async.mmio.release.sys.global.s16", "st.async.mmio.release.sys.global.b32", "st.async.mmio.release.sys.global.u32", "st.async.mmio.release.sys.global.s32", "st.async.mmio.release.sys.global.f32", "st.async.mmio.release.sys.global.b64", "st.async.mmio.release.sys.global.u64", "st.async.mmio.release.sys.global.s64", "st.async.mmio.release.sys.global.f64", "red.async.mmio.release.sys.global.add.u32", "red.async.mmio.release.sys.global.add.s32", "red.async.mmio.release.sys.global.add.u64", "red.async.mmio.release.sys.global.add.s64", "st.async.mmio.release.sys.b16", "st.async.mmio.release.sys.u16", "st.async.mmio.release.sys.s16", "st.async.mmio.release.sys.b32", "st.async.mmio.release.sys.u32", "st.async.mmio.release.sys.s32", "st.async.mmio.release.sys.f32", "st.async.mmio.release.sys.b64", "st.async.mmio.release.sys.u64", "st.async.mmio.release.sys.s64", "st.async.mmio.release.sys.f64", "red.async.mmio.release.sys.add.u32", "red.async.mmio.release.sys.add.s32", "red.async.mmio.release.sys.add.u64", "red.async.mmio.release.sys.add.s64"};
const char* const kClusterNames[] = {"st.async.shared::cluster.mbarrier::complete_tx::bytes.b32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.u32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.s32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.f32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.b64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.u64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.s64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.f64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.b128", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.s32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.u64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.s64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f64", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.b32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.u32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.s32", "st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.b32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.u32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.s32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.f32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.b64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.u64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.s64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.f64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.b128", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.b32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.u32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.s32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.f32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.b64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.u64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.s64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v2.f64", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.b32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.u32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.s32", "st.async.mbarrier::complete_tx::bytes.shared::cluster.v4.f32", "st.async.mbarrier::complete_tx::bytes.b32", "st.async.mbarrier::complete_tx::bytes.u32", "st.async.mbarrier::complete_tx::bytes.s32", "st.async.mbarrier::complete_tx::bytes.f32", "st.async.mbarrier::complete_tx::bytes.b64", "st.async.mbarrier::complete_tx::bytes.u64", "st.async.mbarrier::complete_tx::bytes.s64", "st.async.mbarrier::complete_tx::bytes.f64", "st.async.mbarrier::complete_tx::bytes.b128", "st.async.mbarrier::complete_tx::bytes.v2.b32", "st.async.mbarrier::complete_tx::bytes.v2.u32", "st.async.mbarrier::complete_tx::bytes.v2.s32", "st.async.mbarrier::complete_tx::bytes.v2.f32", "st.async.mbarrier::complete_tx::bytes.v2.b64", "st.async.mbarrier::complete_tx::bytes.v2.u64", "st.async.mbarrier::complete_tx::bytes.v2.s64", "st.async.mbarrier::complete_tx::bytes.v2.f64", "st.async.mbarrier::complete_tx::bytes.v4.b32", "st.async.mbarrier::complete_tx::bytes.v4.u32", "st.async.mbarrier::complete_tx::bytes.v4.s32", "st.async.mbarrier::complete_tx::bytes.v4.f32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.u32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.s32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.u64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.s64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.f64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.b128", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.u32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.s32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.b64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.u64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.s64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v2.f64", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.b32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.u32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.s32", "st.async.weak.shared::cluster.mbarrier::complete_tx::bytes.v4.f32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.b32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.u32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.s32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.f32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.b64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.u64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.s64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.f64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.b128", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.b32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.u32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.s32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.f32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.b64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.u64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.s64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v2.f64", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.b32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.u32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.s32", "st.async.weak.mbarrier::complete_tx::bytes.shared::cluster.v4.f32", "st.async.weak.mbarrier::complete_tx::bytes.b32", "st.async.weak.mbarrier::complete_tx::bytes.u32", "st.async.weak.mbarrier::complete_tx::bytes.s32", "st.async.weak.mbarrier::complete_tx::bytes.f32", "st.async.weak.mbarrier::complete_tx::bytes.b64", "st.async.weak.mbarrier::complete_tx::bytes.u64", "st.async.weak.mbarrier::complete_tx::bytes.s64", "st.async.weak.mbarrier::complete_tx::bytes.f64", "st.async.weak.mbarrier::complete_tx::bytes.b128", "st.async.weak.mbarrier::complete_tx::bytes.v2.b32", "st.async.weak.mbarrier::complete_tx::bytes.v2.u32", "st.async.weak.mbarrier::complete_tx::bytes.v2.s32", "st.async.weak.mbarrier::complete_tx::bytes.v2.f32", "st.async.weak.mbarrier::complete_tx::bytes.v2.b64", "st.async.weak.mbarrier::complete_tx::bytes.v2.u64", "st.async.weak.mbarrier::complete_tx::bytes.v2.s64", "st.async.weak.mbarrier::complete_tx::bytes.v2.f64", "st.async.weak.mbarrier::complete_tx::bytes.v4.b32", "st.async.weak.mbarrier::complete_tx::bytes.v4.u32", "st.async.weak.mbarrier::complete_tx::bytes.v4.s32", "st.async.weak.mbarrier::complete_tx::bytes.v4.f32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.s32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.min.u32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.max.u32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.min.s32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.max.s32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.inc.u32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.dec.u32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.and.b32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.or.b32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.xor.b32", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.u64", "red.async.relaxed.cluster.shared::cluster.mbarrier::complete_tx::bytes.add.s64", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.s32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.min.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.max.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.min.s32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.max.s32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.inc.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.dec.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.and.b32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.or.b32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.xor.b32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.u64", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.shared::cluster.add.s64", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.s32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.min.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.max.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.min.s32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.max.s32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.inc.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.dec.u32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.and.b32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.or.b32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.xor.b32", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.u64", "red.async.relaxed.cluster.mbarrier::complete_tx::bytes.add.s64"};
const U kClusterBytes[] = {4, 4, 4, 4, 8, 8, 8, 8, 16, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 8, 8, 8, 8, 16, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 8, 8, 8, 8, 16, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 8, 8, 8, 8, 16, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 8, 8, 8, 8, 16, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 8, 8, 8, 8, 16, 8, 8, 8, 8, 16, 16, 16, 16, 16, 16, 16, 16, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 8, 8};

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  FILE* f = fopen(argv[2], "wb");
  if (!f) return 3;
  std::vector<U> words(1024);
  Random r{0x5eed4a5fu};
  for (U& x : words) x = U(r.next() >> (r.below(4) * 8));  // small and large numbers, NaN payloads among the floats
  Gpu<U> in(words);
  if (!strcmp(argv[1], "global")) {
    for (U form = 0; form < kGlobal; form++) {
      Gpu<Byte> out(kBytes);
      launch(4, kThreads / 4, 1, 0, global, form, in.p, out.p);
      save(f, out.back());
    }
  } else if (!strcmp(argv[1], "cluster")) {
    Sizes sizes;
    for (U form = 0; form < kCluster; form++) sizes.bytes[form] = kClusterBytes[form];
    for (U form = 0; form < kCluster; form++) {
      Gpu<Byte> out(2048);
      launch(2, kLanes, 2, 2048, cluster, form, in.p, out.p, sizes);
      save(f, out.back());
    }
  } else if (!strcmp(argv[1], "names")) {
    for (const char* n : kGlobalNames) fprintf(f, "global %s\n", n);
    for (const char* n : kClusterNames) fprintf(f, "cluster %s\n", n);
  } else
    return 4;
  return fclose(f) ? 6 : 0;
}
